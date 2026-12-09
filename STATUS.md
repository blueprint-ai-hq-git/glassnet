## ENGLISH

* Byte-level BPE tokeniser, 6,000 merges / 6,256 symbols, **0.000% unknown tokens** by construction (word tokeniser: 2.28% of training tokens and **33.3% of the model's GENERATED tokens were `<unk>`**).
* Held-out **1.581 +- 0.005 bits per character over 3 seeds** (1.587 / 1.581 / 1.577) vs **1.793** for the 12k word tokeniser at the same width, window and epochs - an **11.8% improvement** measured in bits/char so token granularity cannot flatter it. Three seeds, replicated.
* Same model writes readable English fragments instead of loops: repeat-rate over 5-token shingles **0.0%**, `<unk>` in generated text **0.0%**. Source: `lens/prep_bpe_corpus.py`, `data/chat/prepared_bpe`, unit `glassnet-bpe`.

## The live view was showing another dataset's ids, and activations instead of contributions

`lens/liveview.py` picked the newest checkpoint and then always fed it the 12,000-token word-level ids, so on any
6,256-symbol BPE arm it died outright: on `denscon20_s0_best.npz` `internals()` returned
`IndexError: index 8985 is out of bounds for axis 0 with size 6256` and the panel rendered nothing. It also applied
`max(.,0)` to the concept layer, which is `sigmoid` in this model, and printed a concept's **activation** as the whole
story. All three are fixed: ids are chosen by matching the checkpoint's own vocabulary, the activation is the model's
sigmoid, and the table ranks concepts by **contribution** `h_k * answer.W[k, word]` with activation and wire shown as
columns. New instrument `tools/audit_display_surfaces.py` walks liveview, `lens/xray.py` and `demo/explain.py`: on
the published checkpoint `readable_text_13wire_mass90.npz` it executes each of the three and reports **65 displayed
concept rows, 0 raw-activation rows**, every row satisfying `contribution = activation x wire` (xray's residual
against the model's own logit **0.000e+00**, the demo's **-2.81e-06**), `lens/runs/DISPLAY-AUDIT-PUBLISHED.json`.
An earlier version of this audit counted only 52 rows and got the demo's 0 by grepping its source instead of running
it; the 13 rows the demo actually prints are now executed, parsed and checked, and the audit records which checkpoint
each surface really read (`matches_audited_ckpt: true`) instead of assuming it read the one passed on the command line.
Re-run against the 42-wire chat arm (`denscon20_s0_best.npz`, 42 concept rows) it again reports **65 displayed
concept rows, 0 raw-activation rows**, PASS, `lens/runs/DISPLAY-AUDIT-DENSCON20.json` - so the display fix holds on a
second, differently shaped checkpoint and not only on the one it was written against.
No model weights touched, so accuracy is unchanged by construction.

## Sparsity on the concept axis costs nothing at matched density

The top-20 concept mask that earlier arms used was sparse on the wrong axis: it kept 20 of 6,256 words per concept
row, i.e. **840 of 262,752 live wires (0.32%)**, and the median word received **zero** concepts
(`lens/runs/DENSITY-MATCHED-AUDIT.json`). Matched to the word axis - `round(20/42 x 6256) = 2,980` words per concept -
the same mask keeps **125,160 live wires (47.634%)**, covers **6,256 of 6,256 words (100.0%)**, and the median word
carries **20 concepts**; the count is identical at epoch 3 and epoch 24, so the mask does not drift while training.

Trained for 30 epochs with everything else unchanged, held-out assistant-token accuracy is **58.62%**
(`lens/runs/chat/densconmatch_s0_history.jsonl:30`, n=5,979; final-epoch line `lens/runs/chat/DENSITY-CONCEPTS-MATCHED-S0-LOG.txt:118`),
against the **55.0%** bar registered before launch, and **58.67%** for the word-axis top-20 arm at the same epoch
(`lens/runs/chat/ours30topk20_s0_history.jsonl:30`) - a **-0.05 point** difference, i.e. a tie. Full verdict with both
reference arms: `lens/runs/DENSITY-MATCHED-VERDICT.json`.

So how the model *displays* survives heavy sparsity; what it *learns* does not. Keeping 20 words per concept row
(median word: 0 concepts) ends at **17.14%** on the same split (`lens/runs/chat/denscon20_s0_history.jsonl:30`).
Sparsity in the concept-to-word wiring is free only when it is spread evenly across words.

## Decorrelation penalty verified

The named alternative is implemented and gradient-checked: with lambda 0.5, finite differences match at
**1.018e-08** (seed 5) and **1.009e-09** (seed 23); with the term off the earlier **1.684e-10** is
unchanged, so nothing was disturbed. Run 8 pairs it with the direct path: E1 state cosine below 0.5,
E2 KL above 0.05. Sources: `docs/history/DECORRELATION-VERIFIED.md`, `docs/history/SCAN8-PREDICTIONS.md`.

## Run 6 mid-run: state collapse returns, and my plateau call was wrong

At step 3750 (`scan6_ep3750.npz`): KL across six prefix-free words **0.0091** nats (K1 needs 0.05, trending
FAIL) and state cosine **0.9716** (K3 bar is 0.9, so FAIL). Two conclusions: longer training does not raise
input sensitivity, so the readout limit is structural; and the drift I called a plateau at **0.8088** at
step 1000 had reached **0.9716** by step 3750 - that inference from four points was wrong and is recorded
as wrong. Source: `docs/history/SCAN6-MIDRUN-COLLAPSE-RETURNS.md`.

## Incident: run 6 overwrote run 5's checkpoints

All 15 files matching `scan5_ep*.npz` carry mtimes after run 6 started, so **run 5's weights were
overwritten and are gone**; its log and published numbers survive. Root cause: the checkpoint prefix
was hardcoded in the driver, so a run launched with a different log still wrote the same filenames.
Fixed: the driver reads `CK_PREFIX` from the environment and each runner pins its own. The 15 files
were renamed, not deleted, with a sha256 receipt. Source: `docs/history/CKPT-OVERWRITE-INCIDENT.md`.

## Direct path at 25 steps: D1 FAILS, ranking changed 6 of 6

KL across six prefix-free words is **0.0150** nats against a pre-registered bar of 0.05, so D1 FAILS and
the bar is not moved after the fact. The same run shows state cosine **0.0743** and **6 of 6 distinct
top-5 sets** - the model now prefers different next tokens per input while most of the probability mass
still sits on frequent tokens. Honest headline: ranking changed, distribution shape has not. Source:
`docs/history/DIRECT-PATH-KL-AT-25-STEPS.md`.

## Direct path: first non-degenerate, prompt-dependent output

In a 12-step smoke test of the run-7 driver (not a trained result), four different prompts produced four
different strings with no repetition loop: `truffles sarcastic west escaped...`, `cos constitutes
overweight 135 graham...`, `barcelona vietnamese titanium ahead...`, `fabrics defeat fatigue wondering...`.
Every earlier run collapsed to the identical loop `the , . the , .` for every prompt. No accuracy claim -
twelve steps is not training - but it is the first evidence that input reaches the output. Source:
`docs/history/DIRECT-PATH-FIRST-OUTPUT.md`.

## Batched direct path: both bugs found and fixed

The gate failure had two independent causes: `einsum("btd,de->bte")` contracted the wrong axis of
`Wd` (correct: `"bte,de->btd"`), and positions whose target is `<unk>` were scored even though
`<unk>` is banned from prediction. After both fixes, four independent seeds pass at **1.68e-10,
1.60e-10, 2.65e-10, 2.70e-10**. The batched direct-path core is verified and runs at **792** scored
tokens/s. Source: `docs/history/BATCHED-DIRECT-PATH-FIXED.md`.

## Batched gradient: proven wrong, not noise

The batched embedding gradient is stable at **-0.00119500** across eps 1e-4 to 1e-8 while the analytic
value is **+0.00581498** - a different number with a different sign, so it is a real error, not finite-
difference noise, and no relu unit sits near the kink. That implementation stays unused; the single-chunk
direct-path core passes at 2.238e-10 and is the version available for a run. Source:
`docs/history/BATCHED-GRAD-EVIDENCE.md`.

## Batched gradient bug narrowed

Per-parameter finite differences show the fault is isolated: with subset scoring only the embedding
term is wrong (**7.01e-03**), while Wx, Wd, Wh, Wa and ba agree to about **1e-10**. The suspect is the
tied-readout term `dlg.T @ dsel` when positions are masked. Tool: `tools/diag_batched_grad.py`.

## Batched direct path: gate FAIL, not used

The batched direct-path step fails its finite-difference check: worst abs **7.010e-03** at `emb[1,0]`
against a 1e-6 bar. No run uses it. The single-chunk direct-path core passes at **2.238e-10** and is
the version that may be trained. Source: `docs/history/DIRECT-PATH-BATCHED-GATE-FAIL.md`.

## Direct path added to the state core

The published d512 model reaches 37.37% partly because it adds a direct token-to-logits path; the
state core did not. That path is now implemented (`lens/scan_direct.py`) with hand-written gradients
verified numerically to **2.238e-10** abs. It becomes run 7 once run 6 finishes, against the same bar:
KL across six prefix-free words above 0.05 nats. Source: `docs/history/DIRECT-PATH-COMPONENT.md`.

## Frequency prior ruled out

Subtracting log token frequency at decode leaves input sensitivity unchanged: KL **0.0102 -> 0.0104**
nats across six different words, and the output simply loops on a rare token instead of a common one.
Four candidate causes are now eliminated by measurement - instability (fixed), capacity (d512 probe),
bias (1/33 of the logit term), frequency prior. The remaining gap is structural: the readout cannot
amplify 0.01 nats of state signal into different words. Source: `docs/history/FREQ-PRIOR-RULED-OUT.md`.

## Why the output ignores the input

Three tests on run 5's model: **capacity ruled out** (d512, 9,426,402 params, changes KL 0.0102 to
0.0108), **bias ruled out** (input part of the logits is 33x the bias, and removing the bias leaves KL
identical), and the mechanism found: state differences are multi-dimensional but the readout maps them
to nearly one direction (logit cosine **0.88**) - a frequency-prior collapse. Source:
`docs/history/READOUT-MECHANISM.md`.

## Run 5: accuracy doubled, speech still broken

With the spectral fix, held-out accuracy went **2.34% -> 5.34%** (loss 7.2164 -> 7.5663) - the first
state-core gain that came from the model reading its input. Generations still loop, and the measured
cause is that the output distribution barely changes with input: cosine **0.991**, KL **0.0102** nats
across six different words. Source: `docs/history/SCAN-RUN5-RESULT.md`.

## Run 5 drift: decelerating, plateau below the bar

Pairwise state cosine across six prefix-free words: **0.2068, 0.5029, 0.6878, 0.7680, 0.8088** at steps
120 / 250 / 500 / 750 / 1000. Increments shrink (+0.30, +0.19, +0.08, +0.04), so it plateaus under the
0.9 input-blindness bar instead of crossing it. My earlier prediction of a crossing near step 1000 was
wrong and is recorded as such. Source: `docs/history/SCAN5-STATE-DRIFT.md`.

## Run 5: state similarity climbing

Same six prefix-free words, three checkpoints: pairwise state cosine **0.2068 -> 0.5029 -> 0.6878** at
steps 120, 250, 500, with the radius held at 0.900 and tanh slope 0.975. The run-4 collapse is not
happening, but the drift is monotone and heading for the 0.9 input-blindness bar. Source:
`docs/history/SCAN5-STATE-DRIFT.md`.

## Run 5 mid-flight: fix holding

At step 250 the recurrent radius is **0.900**, state norms about **2.0**, tanh slope **0.984**, and
the pairwise state cosine across six prefix-free words is **max 0.5029** (run 4 was +1.0000). The
fix survives training, though similarity drifted up from 0.2068 at step 120, which is being watched.
Source: `docs/history/SCAN5-MIDRUN-STATE-CHECK.md`.

## Spectral fix, test 2: PASS

Holding the recurrent radius at 0.9 with prefix-free prompts gives max state cosine **0.2068**
(mean 0.1216) where run 4 gave **+1.0000** for every pair, with tanh slope **0.98964**. The
input-blindness is a consequence of an unconstrained recurrent matrix. Source:
`docs/history/SPECTRAL-FIX-TEST2.md`. Accuracy from the 1500-step run with this fix is pending.

## Spectral fix, test 1

Holding the recurrent radius at 1.0 removed the saturation (state norm 15.96 to 3.5, tanh slope
0.005 to 0.954) but the pre-registered falsifier still fired: max pairwise state cosine **0.9885**
against a 0.9 bar. Test prompts shared a prefix, which is a confound. Source:
`docs/history/SPECTRAL-FIX-TEST1.md`.

## State core: input-blind, cause found

Four different prompts produce the same state (pairwise cosine **+1.0000**), state norm **15.96**,
tanh slope **0.00516**, and the recurrent matrix has **spectral radius 3.406** - the loop saturates
and destroys the input. All four failed runs had one cause. Source: `docs/history/INPUT-BLIND-STATECORE.md`.

## State core, run 4

8x throughput (792 vs 99 scored tokens/s) produced held-out loss **7.2164**, accuracy **2.34%** -
slightly worse than run 3 (6.9472 / 2.58%). More tokens at this size is not the lever. Source:
`docs/history/SCAN-RUN4-RESULT.md`.

## Release

`v0.1.0` is published: https://github.com/blueprint-ai-hq-git/glassnet/releases/tag/v0.1.0 - both checkpoints, the tested Colab, the checksums, and the
limits stated before the features. Verified against the GitHub API on 2026-11-09.

## 2026-11-07

Today's changes, each with its log line: `docs/history/DAILY-2026-11-07.md`.

# Where GlassNet is right now

Updated: 2026-11-06. Every figure below comes from a run recorded in `docs/history/` or `lens/runs/`.

## Honest completion

| Area | Done | Note |
|---|---:|---|
| Autograd engine | 100% | gradients verified to 7.5e-10 abs / 1.8e-07 rel (live check, 9/9 PASS) |
| Our optimiser | 100% | built and measured. A 3-seed sweep at its own rung, scored best-masked-per-seed, puts it +0.78 points over SGD's best setting there (28.59% vs 27.81%, `docs/history/PUBLIC-NUMBER-AUDIT.md:73`, `docs/history/PUBLIC-NUMBER-AUDIT.md:74`) and level at matched epoch; it fails the stability bar (1.89 pp spread) - not the 4.3 points once published. That arm used a different rung and SGD at lr 1.0 with no decay, so it is not the ladder result: on the capped-window ladder with final VAL, our rule leads only at 500k and plain SGD is ahead from 2M up (`docs/history/RULE-COMPARISON.md`) |
| KV cache | 100% | 2.29x faster (0.483 -> 0.211 ms/token), identical output |
| Exports (npz/safetensors/gguf) | 95% | safetensors export of the best checkpoint pending |
| Local server | 95% | serves, not yet load-tested |
| Live inspector | 85% | real weights on :8770, read-only |
| Measurement rig | 95% | every run logged to JSONL |
| Named concepts | 60% | 256 neurons, audit runs, coverage printed |
| Our own architecture | 40% | built and measured; **lost** to the plain shape |
| Safety layer | 10% | designed, not built |
| Coherent conversation | 15% | grammar real, content weak |
| Complete readability | 10% | partial coverage only |
| **Machine (engineering)** | **~90%** | |
| **Intelligence (model quality)** | **~22%** | |
| **Project ready to ship** | **~32%** | |

## What this means in one paragraph

The scaffolding around the model is genuine engineering: hand-derived gradients that pass numerical checks,
an optimiser that measurably beats SGD, a cache that is 2.29x faster with identical output, and a system that
stops and resumes without losing work. The model itself is not good yet - 37.37% held-out next-token
accuracy at best. Anyone claiming this is a working assistant would be lying, and the numbers in this
repository are the proof of that.

## Best numbers

| Metric | Value | Where |
|---|---:|---|
| Best held-out accuracy | 37.37% | d=512, full corpus, 6 epochs |
| d=256 full corpus | 35.26% | by position, `lens/runs/ATTN-GRADE-RUN.txt:28` (legacy by-id: 26.31%) |
| d=256, 2M windows | 24.20% | seed 1, by position, `lens/runs/GPU-BEST.txt:64` |
| d=512, 3 epochs, 2M windows (run twice) | 24.39% / 24.40% (ppl 109.90 both) | same script, 0.01 pp spread between two runs a day apart, `docs/history/D512-REPRODUCIBILITY.md` |
| Parameters, shipped d=256 model | 5,908,686 | counted off the model object; `docs/history/PARAM-AUDIT.md`, also `lens/runs/GPU-BEST.txt:57` |
| Optimiser vs SGD (matched sweep, 3 seeds) | 28.59% vs 27.81% best-epoch mean; 29.12% vs 27.15% at matched epoch | `docs/history/PUBLIC-NUMBER-AUDIT.md` |
| Gradient check | 7.5e-10 abs / 1.8e-07 rel (live check, 9/9 PASS) max error | `tests/test_gradcheck.py` |
| KV cache speedup | 2.29x (0.483 -> 0.211 ms/token, 2,069 -> 4,747 tokens/s) | `lens/runs/KV-CACHE-MICRO.txt` |
| Arithmetic, unseen operands | 0.0% exact | digit 0 alone: 100%; two different runs, `lens/runs/ARITHMETIC.txt` and `lens/runs/ARITH_DIAG.txt` |

## Levers measured and closed

These were tested one change at a time against a matched reference, and lost on every seed.
They are listed so nobody has to re-run them.

| Lever | Result | Where |
|---|---|---|
| Attention (bare single head, no position) at 20k windows | 8.21% vs 11.02% reference, 2 seeds, -2.81 | `docs/history/CTX-ATTN-ARMS.md` |
| Window 64 (double tokens per example) at 20k windows | 9.45% vs 11.02% reference, 2 seeds, -1.57 | `docs/history/CTX-ATTN-ARMS.md` |

## Measurement bugs found and fixed

A wrong number is worse than a missing one, so these are listed with the correction.

| Bug | What it did to the numbers | Where |
|---|---|---|
| Talk decoder left-padded short prompts with token id 0 (`<unk>`) | 20-23 of 32 context slots were `<unk>` for the project prompts, so 95.1% (d256) / 96.5% (d512) of the reply tokens were `<unk>`; pad-free the same weights measure 26.4% / 21.5% | `docs/history/PROMPT-ENCODING.md` |
| Architecture table added the proposed recurrent core and counted the tied embedding twice | published "7,081,122 parameters"; the shipped model prints **5,908,686**, so the count was overstated by 1,172,436 (19.8%) | `docs/history/PARAM-AUDIT.md` |
| Cost table added a stage labelled "runs 32x" exactly once | published 0.1446 ms/token; with the core counted the 32 times it runs, the same rows give 0.2283 ms | `docs/history/PARAM-AUDIT.md` |
| KV cache speedup "9.7x" had no run file behind it | only the prose figure existed (0.217 vs 2.115 ms, `docs/history/STATE.md:2730`); the recorded micro-benchmark is **2.29x** (0.483 -> 0.211 ms/token, identical to 5.3e-06) | `lens/runs/KV-CACHE-MICRO.txt` |
| `wall_ab_grade.py` P2 computed `on - off` but graded the pre-registered `off - on` band | the falsifier (`on - off < 0.5`) fired on a real 3.11 pp LOSS and called it "earns under 0.5 pp"; the -1.0..-6.0 band was unreachable, so a perfect result would still have printed "OUTSIDE". Numbers unchanged (-1.39 / -3.11), only the sentence was wrong | `docs/history/GRADER-P2-SIGN.md` |
| A 200k-window arm ran at 19:05 on `data/chat/prepared` with plain SGD | its VAL 13.12% looks like progress next to the 20k numbers but is **not comparable**: 13.3M vs 294.2M cached tokens, gates OFF vs `ours`, 13,651 vs 87,035 val windows, 40 vs 36 concepts. Recorded as a run, never as evidence - it also had no queue entry and no pre-registered prediction | `docs/history/UNSCHEDULED-DATASCALE-RUN.md` |
| Same command, same seed, three runs at the 20k-window rung | VAL acc 11.32 / 10.79 / 10.29 and ASST 11.96 / 11.42 / 10.92 - a **1.03 pp spread**, not the 0.01-0.02 pp measured on the d512 / 2M-window path. The small figure must not be carried to this rung, and a +/-1.25 band around one draw cannot serve as a control at n=1 seed | `docs/history/REF-REPRO.md` |
| `train_chat.py` printed `len(Xtr) / params` under the label "tokens per parameter" - but `len(Xtr)` counts **windows** | every such figure in every log is low by exactly 32x, and the "UNDER-TRAINED" verdict was computed on it: the d=512 / 4M-window rung printed **0.26 (UNDER-TRAINED)** when it truly had **8.22 (`adequate`)**, and the d=256 arms are 0.17 / 1.68 / 4.20 at 20k / 200k / 500k windows, not 0.01 / 0.05 / 0.13. Recorded once as a *prediction* error (`AUTOPILOT-LOG.md:4552`) and never fixed in code; now computes tokens and prints the old ratio beside it so old logs stay comparable. Second unit question under it: `chat_data.py:166` uses `stride = window // 2`, so the figure counts token INSTANCES - the headline's 34.74 is 18.90 distinct tokens/param per epoch, i.e. about half. Thresholds left alone | `docs/history/TOKENS-PER-PARAM-MISLABEL.md`, `lens/scripts/train_chat.py:830` |
| A restarted run rewrote `<out>_best.npz` from its own epoch 1 | `wall_off_s0`'s epoch-3 checkpoint was replaced by an aborted second attempt's epoch 1. Repaired earlier; the **guard is now wired into the trainer and proven at the call site** (2 hunks, patch sha256 f10dc89e -> e5acd0aa, 4/4 unit tests, `--check` import=True call=True, and the end-to-end pair: run 2 printed 1 `CLOBBER GUARD` line, archived run 1's best.npz as sha256 b349a10b... with a receipt, and wrote its own 422ebc7e...) | `docs/history/BEST-CKPT-GUARD-APPLIED.md`, `lens/runs/BEST-CKPT-GUARD-E2E.txt` |

Every percentage on this page and in `README.md` that carries a `file:line` citation is now checked mechanically: `lens/scripts/check_public_cites.py` opens each cited line and fails if the quoted number is not on any cited line of that row (missing file, line past the end, blank line, or a number that appears nowhere it cites). Current state: **33 cited rows on these two pages and 56 across all of `docs/history`, 0 problems**. It has already earned its keep three times - it found a citation to a **blank** line (`STATE.md:2768`, the 37.37% claim, now `:2770`) and a table row that cited the `final VAL` line while also quoting that arm's ASST, a number only on the epoch line (`WALL-AB.txt:850` -> `:765`) - and a third time on this very page, catching a new 2M row that quoted a
best-checkpoint 22.82% cited only to the final-epoch line. It does not judge which column a number came from - that mistake (P1, VAL vs ASST) still needs a human eye.

**The 17.43% arm's checkpoint now verifies mechanically, and one arm has none.** `verify_wall_ab_ckpt.py` used to split a log at `----- off seed N` markers, so a run launched before that convention existed - the seed-0 200k arm behind 17.43% - was invisible to it and the tool answered about a stale block appended after it. With leading unmarked segments parsed, **20 arms across 11 logs** now verify: `datascale_honest_s0` has 3,811,534 params as announced, best checkpoint = epoch 2, and `sha256(best) == sha256(ep2)` with identical arrays. The single remaining problem is the 11.04% / 41-concept run on `data/chat/prepared`: it announces **3,912,509** params but the tag its save line names resolves to the honest seed-1 checkpoint at **3,811,534**, so that run has **no checkpoint of its own** - which matches `docs/history/UNSCHEDULED-DATASCALE-RUN.md` (recorded as a run, never as evidence). Note: `docs/history/VERIFIER-SEGMENTATION.md`.

**Held-out sets are disjoint by construction, at every scale.** Above 200,000 train windows the trainer skips its exact content walk and prints the skip (`train_chat.py:783-787`); every data-scale arm here - 500k, 2M, 16.9M - exceeded that, so none printed a walk. It is redundant: the train/val split is assigned per conversation (`chat_data.py:133`), windows are selected per conversation by that flag (`chat_data.py:165`), and windows never cross a conversation boundary (`chat_data.py:166`), so a train and a val window cannot share tokens; the vocabulary is built from train text only (`chat_data.py:119`). What is still unchecked is corpus-level duplication (a val conversation that is a near-copy of a train one) - that would inflate every number here and has never been tested. Note: `docs/history/DISJOINTNESS-STATED-LIMIT.md`.

## Wall A/B (concept-wall bottleneck) - FINISHED 2026-11-06 17:51, six arms, P1 FAILs as coded (band mixes two columns)

Question: docs/history/PROBLEMS.md OPEN #1. Design + predictions written before any run:
docs/history/WALL-AB-PREDICTIONS.md (P1-P5, plus P6 "supervision must not move a number").
Full write-up with the grader's own words: `docs/history/WALL-AB-VERDICT.md`.

| arm | seed | final val ppl | val acc | concepts | params | source |
|---|---|---:|---:|---:|---:|---|
| wall_off (no bypass) | 0 | 399.50 | **12.18%** | 20/36 | 3,811,534 | lens/runs/WALL-AB.txt:201-202 |
| wall_on (tied full-rank bypass, +2,097,152 params) | 0 | 575.00 | 10.79% | 20/36 | 5,908,686 | lens/runs/WALL-AB.txt:477-478 |
| wall_r64 (rank 64, +1,292,416 params) | 0 | 550.85 | 11.28% | 24/36 | 5,103,950 | lens/runs/WALL-AB.txt:664-665 |
| wall_off (no bypass) | 1 | 395.80 | **12.79%** | 26/36 | 3,811,534 | lens/runs/WALL-AB.txt:850-851 |
| wall_on (tied full-rank bypass) | 1 | 628.41 | 9.68% | 22/36 | 5,908,686 | lens/runs/WALL-AB.txt:1036-1037 |
| wall_r64 (rank 64) | 1 | 521.68 | 10.87% | 26/36 | 5,103,950 | lens/runs/WALL-AB.txt:1222-1223 |

Runner marker: `lens/runs/WALL-AB.txt:1226 ===== WALL-AB DONE 2026-11-06 17:51 arms_missing=0`.
Reference for the same 20k-window rung: 11.96 / 10.08 (mean 11.02%), lens/runs/CTX-ATTN.txt.

Verdicts as printed by `lens/scripts/wall_ab_grade.py` (output `lens/runs/WALL-AB-GRADE.txt`,
sha256 ac55e35b..., 6 rows in `lens/runs/WALL-AB-RESULTS.tsv`):

* **P1 FAIL as coded, but the band mixes two columns** - the 10.0-12.5 band was derived from `ASST` values
  (11.96 / 10.08 at `LEARNCURVE.txt:4773` and `:4960` - not in the file the predictions cite, which has no
  such numbers) and then applied to the `VAL` column. On the graded column `wall_on` s0 10.79% is inside
  the band and s1 9.68% is 0.32 pp below the floor. Compared on the SAME column the control reproduces
  within 0.55 pp on both seeds (VAL -0.53 / +0.15, ASST -0.54 / +0.22), and the trainer commands and the
  five config-header lines match field for field. So this FAIL is a metric mismatch, **not** evidence that
  the rung drifted. The gate keeps its coded verdict - re-deriving it after seeing the result is exactly
  what a gate must not do - so until the maintainer rules, no delta against the stored rung is quoted. Both readings
  with all numbers: `docs/history/WALL-AB-P1-METRIC.md`.
* **P2 OPPOSITE SIGN** - off minus on = +1.39 (s0), +3.11 (s1). Removing the bypass did not cost the
  predicted 1-6 points; on both seeds it was ahead.
* **P3 MIXED** - r64 minus on = +0.49 (s0), +1.19 (s1): not below `on` on either seed, so "rank 64 is
  under-provisioned" is unsupported, but the dose is not clean at seed 1 either.
* **P4 PASS** - mean train-minus-val gap off +8.35 vs on +28.98, i.e. 20.63 pp smaller with 2.1M fewer
  parameters: at this rung the big gap follows capacity.
* **P5 CONTRADICTION CONFIRMED** - the no-bypass arm is above the bypass arm by more than 1.0 pp on both
  seeds, reported as a finding against the plan, not as noise.
* **P6 not triggered** - the resumed arms' recorded command lines match `run_wall_ab.sh` field-for-field
  (only shell quoting of the seed differs), so the resume is valid and its arms are poolable.

What that means: the A/B does **not** establish that the concept wall is lossy, and it does not license
the wider-residual build. It is a coherent lead - same direction on both seeds, 2.1M fewer parameters,
far less overfit - and its control reproduces on a matched comparison, but the pre-registered gate as
coded still says FAIL, so nothing is quoted against the stored rung until that is ruled on. If the maintainer
adopts the metric-consistent reading, the deltas become quotable and the plan's next lever is data scale;
if he keeps the gate as coded, the control has to be re-run before the block can be read at all.

A third run of the same command, same seed, launched at 18:07 and finished at 18:15, landed at VAL 10.29% /
ASST 10.92% (`lens/runs/REF-REPRO.txt`) - so three draws of one configuration span **1.03 pp**, and P1's
+/-1.25 band around a single draw cannot work as a control at n=1 seed. Full write-up:
`docs/history/REF-REPRO.md`.

### Replication on fresh seeds (WALL-REP) - finished 2026-11-06 18:56

A separate pre-registered block (`docs/history/WALL-REP-PREDICTIONS.md`), own log
`lens/runs/WALL-REP.txt`, own tags - its arms are **not** in the six-arm table above.

| arm | seed | VAL acc | ASST acc | source |
|---|---|---:|---:|---|
| wall_rep_off (no bypass) | 2 | **13.40%** | 13.83% | lens/runs/WALL-REP.txt:329 |
| wall_rep_on (tied bypass) | 2 | 9.98% | 10.65% | lens/runs/WALL-REP.txt:110 |
| wall_rep_off (no bypass) | 3 | **13.26%** | 13.72% | lens/runs/WALL-REP.txt:517 |
| wall_rep_on (tied bypass) | 3 | 11.21% | 11.99% | lens/runs/WALL-REP.txt:705 |

**R1 direction PASS** (+3.42 at seed 2, +2.05 at seed 3), **R2 magnitude PASS** (both inside the predicted
1.0-4.0 pp), **R3 noise bound FAIL** (the `on` arm spans 1.53 pp over four draws against a 1.5 pp bound -
missed by 0.03), **R4 not pooled PASS**. All four seeds now put the no-bypass arm ahead:
+1.39 / +3.11 / +3.42 / +2.05. Because R3's pre-registered falsifier says a span above 1.5 pp means "no
delta may be quoted at all", **no delta is quoted here and none is claimed as significant** - the numbers
are shown, the rule is not re-read. Checkpoints: 4 arms, 0 provenance problems
(`verify_wall_ab_ckpt.py lens/runs/WALL-REP.txt`). Full write-up: `docs/history/WALL-REP-RESULT.md`.

Every arm's checkpoint has been machine-checked against the epoch its log line named
(`lens/scripts/verify_wall_ab_ckpt.py`, output `lens/runs/WALL-AB-CKPT-VERIFY.txt`,
sha256 4e11965f...: **6 arms, 0 provenance problems**; the 5-arm version is kept, not deleted, at
`lens/runs/archive/ckpt_verify_5arms_2026-11-06/`, sha256 6b55befd...).
Supervisor: lens/scripts/run_wall_ab_resume2.sh via the chain (label wall_ab_resume2), log
`lens/runs/WALL-AB.txt` (1,226 lines).

## Data scale at d=256 - the first lever that moved this rung (2026-11-06 19:29)

One flag changed (`--max-windows 20000` -> `200000`), everything else identical: same corpus, same command,
same concept module (the auto-kept set is data-dependent: 37 kept at 20k windows, 36 at 200k), **same 3,811,534 parameters**, no bypass, seed 0 - and the **same 87,035-window
held-out set** in both runs (`n=44418` masked / `n=58191` assistant positions in each epoch-3 line, verified
from both logs), so the extra data cannot have come from resizing the scored set.

| run | seed | windows | VAL acc | ASST acc | final ppl | source |
|---|---:|---:|---:|---:|---:|---|
| `wall_off` | 0 | 20,000 | 12.18% | 13.00% | 399.50 | `lens/runs/WALL-AB.txt:116` |
| `datascale_honest_s0` | 0 | 200,000 | **17.43%** | 18.61% | 207.29 | `lens/runs/DATASCALE-HONEST.txt:230` |
| `wall_off` | 1 | 20,000 | 12.79% | 13.21% | 395.80 | `lens/runs/WALL-AB.txt:765` |
| `wall_off` | 2 | 20,000 | 13.40% | 13.83% | 384.39 | `lens/runs/WALL-REP.txt:329`, reproduced exactly by `DATASCALE-20K-S2.txt` |
| `datascale_honest_s1` | 1 | 200,000 | **19.71%** | **20.82%** | **184.32** | `lens/runs/DATASCALE-HONEST-s1.txt:262` |
| `datascale_honest_s2` | 2 | 200,000 | **20.50%** | **21.47%** | **180.30** | `lens/runs/DATASCALE-HONEST-s2.txt:256` |
| `datascale_500k_s0` | 0 | **500,000** | **20.81%** | **21.82%** | **171.47** | `lens/runs/DATASCALE-500K.txt:392` |
| `datascale_2m_s0` | 0 | **2,000,000** | **21.29%** | **22.60%** | **149.14** | `lens/runs/DATASCALE-2M.txt:1142`; best checkpoint ep2 ASST **22.82%** at `lens/runs/DATASCALE-2M.txt:817` |
| `datascale_500k_nogate_s0` (**gates OFF** control) | 0 | 500,000 | **22.05%** | **23.22%** | **140.27** | `lens/runs/DATASCALE-500K-NOGATE.txt:69` |
| `sgd_500k_s0` (**plain SGD**, gates OFF) | 0 | 500,000 | 19.81% | 20.38% | 221.78 | `lens/runs/SGD-500K.txt:66` (concepts 31/36) |
| `datascale_2m_nogate_s0` (**gates OFF**, 2M) | 0 | 2,000,000 | **23.12%** | **24.96%** | **104.71** | `lens/runs/DATASCALE-2M-NOGATE.txt:69` |
| `datascale_4m_nogate_s0` (**gates OFF**, 4M) | 0 | 4,000,000 | **23.74%** | **25.71%** | **95.99** | `lens/runs/DATASCALE-4M-NOGATE.txt:69` |
| `datascale_4m_nogate_ep6_s0` (**gates OFF**, 4M, 6 epochs) | 0 | 4,000,000 | **23.92%** | **25.92%** | **93.72** | `lens/runs/DATASCALE-4M-NOGATE-EP6.txt:73` |
| `datascale_4m_nogate_s1` / `_s2` (**gates OFF**, 4M, seeds 1-2) | 1, 2 | 4,000,000 | **24.13% / 24.03%** | **25.84% / 25.84%** | **93.88 / 93.52** | `lens/runs/DATASCALE-4M-NOGATE-SEEDS.txt:69` (seed 1) and `lens/runs/DATASCALE-4M-NOGATE-SEEDS.txt:219` (seed 2) |
| `datascale_8m_nogate_s0` (**gates OFF**, 8M) | 0 | 8,000,000 | **24.51%** | **26.46%** | **87.55** | `lens/runs/DATASCALE-8M-NOGATE.txt:235` |
| `datascale_16m_ours_s0` (**our step rule**, 16M) | 0 | 16,000,000 | **24.58%** | **26.40%** | **84.47** | `lens/runs/DATASCALE-16M-OURS.txt:225` (epoch line: VAL/ASST/ppl) and `lens/runs/DATASCALE-16M-OURS.txt:226` (final, concepts) |
| `datascale_4m_ours05_s1..s2` (**our rule, opt-lr 0.5**, 4M, seeds 1-2) | 0 | 4,000,000 | **26.10 / 25.84** (3-seed mean **26.00**, spread 0.26 pp) | — | **85.61 / 86.02** | `lens/runs/DATASCALE-4M-OPT05-SEEDS.txt:151` and `lens/runs/DATASCALE-4M-OPT05-SEEDS.txt:301` |
| `datascale_4m_ours025_s0` (**our rule, opt-lr 0.25**, 4M) | 0 | 4,000,000 | **26.78%** | — | **88.18** | `lens/runs/DATASCALE-4M-OPT025.txt:154` and `lens/runs/DATASCALE-4M-OPT025.txt:155` |
| `datascale_8m_ours05_s0` (**our rule, opt-lr 0.5**, 8M) | 0 | 8,000,000 | **26.63%** | **28.65%** | **77.86** | `lens/runs/DATASCALE-8M-OPT05.txt:154` (VAL/ASST/ppl) and `lens/runs/DATASCALE-8M-OPT05.txt:155` (concepts) |
| `datascale_4m_ours05_s0` (**our rule, opt-lr 0.5**, 4M) | 0 | 4,000,000 | **26.06%** | **27.98%** | **85.60** | `lens/runs/DATASCALE-4M-OPT05.txt:154` (VAL/ASST/ppl) and `lens/runs/DATASCALE-4M-OPT05.txt:155` (concepts) |
| `datascale_16m_ours05_s0` (**our rule, opt-lr 0.5**, 16M) | 0 | 16,000,000 | **26.76%** | **28.85%** | **71.69** | `lens/runs/DATASCALE-16M-OURS05.txt:225` (VAL/ASST/ppl) and `lens/runs/DATASCALE-16M-OURS05.txt:226` (concepts) |
| `datascale_8m_sgd_s0` (**plain SGD**, 8M) | 0 | 8,000,000 | **27.58%** | — | **93.68** | `lens/runs/DATASCALE-8M-SGD.txt:151` |
| `datascale_2m_ours05_s0` (**our rule, opt-lr 0.5**, 2M) | 0 | 2,000,000 | **24.81%** | — | **99.79** | `lens/runs/DATASCALE-2M-OURS05.txt:154` |
| `datascale_500k_ours05_s0` (**our rule, opt-lr 0.5**, 500k) | 0 | 500,000 | **22.97%** | — | **139.47** | `lens/runs/DATASCALE-500K-OURS05.txt:155` |
| `datascale_16m_sgd_ep6_s0` (**plain SGD, 6 epochs**, 16M) | 0 | 16,000,000 | **28.61%** | — | **72.25** | `lens/runs/DATASCALE-16M-SGD-EP6.txt:227` |
| `datascale_16m_sgd_lr02_s0` (**plain SGD, lr 0.2**, 16M) | 0 | 16,000,000 | **27.90%** | — | **91.17** | `lens/runs/DATASCALE-16M-SGD-LR02.txt:151` |
| `datascale_2m_sgd_s0` (**plain SGD**, 2M) | 0 | 2,000,000 | **25.10%** | — | **133.41** | `lens/runs/DATASCALE-2M-SGD.txt:151` |
| `datascale_4m_sgd_s0` (**plain SGD**, 4M) | 0 | 4,000,000 | **26.51%** | — | **110.50** | `lens/runs/DATASCALE-4M-SGD.txt:151` |
| `datascale_16m_nogate_s0` (**plain SGD**, 16M) | 0 | 16,000,000 | **28.30%** | **30.42%** | **80.15** | `lens/runs/DATASCALE-16M-NOGATE.txt:136` (epoch line: VAL/ASST/ppl) and `lens/runs/DATASCALE-16M-NOGATE.txt:213` (final, concepts) |

**Three seeds, three matched pairs: mean gain +6.42 pp.** Val acc 17.43% / 19.71% / 20.50% against 20k
baselines of 12.18% / 12.79% / 13.40%, so the paired gains are **+5.25, +6.92 and +7.10 pp** (mean **+6.42**),
mean VAL **19.21%**. The baseline and the arm rise together - a seed that gives a stronger 20k run also gives a
stronger 200k run - which is why the paired gain spans only 1.85 pp while the 200k values themselves span
3.07 pp; the paired gain is the number to quote. Seed 1 passed every pre-registered check (band R1, ppl R2,
concepts C1); seed 2's band check **failed by 0.32 pp on the high side**, the direction its prediction doc had
pre-named as "the band was too conservative", while its mean and concept checks passed. Graders:
`lens/scripts/datascale_grade.py`, `lens/scripts/datascale_seed2_grade.py`; write-ups
`docs/history/DATASCALE-SEED1-RESULT.md`, `DATASCALE-SEED2-RESULT.md`, `DATASCALE-20K-S2-RESULT.md`.

**The lever bends flat between 500k and 2M in the GATED method - and the ungated rung says that was partly the gates.** 2,000,000 windows at seed 0 reached
**21.29% VAL / 22.60% ASST / ppl 149.14**, concepts 36/36, and the pre-registered checks split: T1 (> 20.81%)
PASS at **+0.48 pp**, T3 and T4 PASS, **T2 FAIL** (landed 0.21 pp below its 21.5% floor) and **C4 FAIL** (epoch 3
at 21.29% is 0.40 pp *below* epoch 2, so the best checkpoint - ASST 22.82% - is epoch 2, not the final one). The
whole seed-0 ladder is now 12.18 -> 17.43 -> 20.81 -> 21.29%, i.e. **1.58, then 2.56, then 0.24 pp per
doubling**: 100x data bought +9.11 pp in total and the last 4x bought 5.3% of it, while perplexity kept falling
(399.50 -> 149.14) as accuracy stopped rising. So the earlier "not flattened at 200k" note is now completed by
the rung above it: the curve rose one more step and then flattened, and 0.24 pp/doubling is inside the 3.07 pp
seed spread, so the last rung is not distinguishable from noise on one seed. Source: `lens/runs/DATASCALE-2M.txt:1142`;
grader `lens/scripts/datascale_ladder_grade.py 2m`; write-up `docs/history/DATASCALE-2M-RESULT.md`. Not
comparable to the older 2M result at batch 1024 (24.20%) - different batch and sampling path.

**Re-run at 2M with the gates off, the flat curve moves: 23.12% VAL / 24.96% ASST / ppl 104.71**, against the gated
twin's 21.29 / 22.60 / 149.14 - **+1.83 pp for the same data, and 8.75x faster** (249 s/epoch against 2,081-2,279).
All five pre-registered checks pass except U2, which missed *high*: I predicted at most +1.0 pp over the ungated
500k arm and it bought **+1.07 pp** (21.5-23.0 band, got 23.12) - the direction its own falsifier named as "above
23.0 reopens the ladder". So the two curves are 500k 20.81 -> 2M 21.29 gated (**0.24 pp/doubling**) and 22.05 ->
23.12 ungated (**0.54 pp/doubling**): both flatten, the gated one flattens hardest, and the ungated curve is still
climbing. **23.12% is the highest d=256 held-out number on record** (previous best 21.29% gated), and still 14.25 pp
below the d=512 headline. The gates-off effect has now been measured at two rungs, same direction, similar size
(+1.24 pp at 500k, +1.83 pp at 2M), with the mechanism visible in train accuracy (35.10% ungated vs 21.14% gated).
Source: `lens/runs/DATASCALE-2M-NOGATE.txt:69`; write-up `docs/history/NOGATE-2M-RESULT.md`. One seed per
configuration - the 3.07 pp seed spread at 200k is larger than either delta, so direction and speed are solid and
effect size is not.

**And it is still paying at 4M.** 4,000,000 windows, gates off: **23.74% VAL / 25.71% ASST / ppl 95.99**, concepts
36/36, 484-490 s per epoch (`lens/runs/DATASCALE-4M-NOGATE.txt:69`). Paired to the 2M ungated arm that is **+0.62 pp
for 2x data = 0.62 pp/doubling**, against 0.54 pp/doubling for the 500k->2M step: the ungated rate has not decayed,
which is the opposite of what the gated ladder reported. All five pre-registered checks passed (V1 > 23.12, V2 inside
23.4-24.6, V3 ppl < 104.71, V4 mechanical, V5 concepts), and the one generic check that failed is C4 - **epoch 3
equals epoch 2 to two decimals (23.75 -> 23.74)** while perplexity kept falling, so the arm plateaued on accuracy
inside the run. That plateau is the next question, not more data: the arm is limited by its 15,625 steps x 3 epochs,
so "more epochs at 4M" and "bigger batches" are different experiments and neither has been run. 23.74% is the best d=256 number in this **capped-window ladder** (<=4M windows, 3 epochs, honest mix) - 2.45 pp
above the gated 2M arm and 13.63 pp below the d512 headline - but it is **not** the best d=256 number in the
project: full-corpus d=256 runs reach **35.72% by position** (`docs/history/STATE.md:146`, 16.9M windows,
6 epochs), 10.01 pp higher on the comparable metric. Source for the 23.74% row: `lens/runs/DATASCALE-4M-NOGATE.txt:69`. One seed;
the 3.07 pp spread at 200k dwarfs the +0.62 pp. Write-up: `docs/history/NOGATE-4M-RESULT.md`.

**The step gain survives seeds, and the crossing is still unlocated.** At 4M with `--opt-lr 0.5`, seeds 1 and 2 give 26.10% and 25.84% (`lens/runs/DATASCALE-4M-OPT05-SEEDS.txt:151`, `lens/runs/DATASCALE-4M-OPT05-SEEDS.txt:301`); with seed 0's 26.06% (`lens/runs/DATASCALE-4M-OPT05.txt:154`) the three-seed mean is **26.00%** over a 0.26 pp range (`docs/history/NOGATE-4M-OPT05-SEEDS-RESULT.md:9` stands for that computed mean; this paragraph does not recompute it). That clears the best old-step seed (24.13) by 1.87 pp, so the +2.2 pp is not a single-seed artefact. It does not change the top of the table: nothing in this rule reaches plain SGD's 28.30% at 16M (`lens/runs/DATASCALE-16M-NOGATE.txt:213`), and no rung between 500k and 16M has both rules measured - the next arm is a 4M plain-SGD run to bracket where the ordering flips. S5 failed on one concept (seed 1: AUROC 0.9909, fires 0.016 vs a 0.02 floor) and is recorded as a miss, with the audit in `docs/history/CONCEPT-FLOOR-AUDIT.md`.

**At matched settings the rule gap is a smooth monotone, and our rule only wins at 500k.** Filling every rung for both rules (our 0.5 arm against SGD's default) gives: 500k **+3.16** for ours, then -0.29, -0.51, **-0.95** and **-1.54** at 2M / 4M / 8M / 16M (`lens/runs/DATASCALE-8M-SGD.txt:151` is the 8M SGD cell; the rest are cited in `docs/history/RULE-COMPARISON.md`). Five rungs, one configuration change, a monotone - not a step change at a particular rung, which is what my earlier 'level at 2M-4M' sentence implied. Individually the two smallest cells are inside one-seed noise; the monotone across five rungs is what carries the claim. The step effect over the same fill-in reads **+0.92 / +1.69 / +2.03 / +2.12 / +2.18** at 500k / 2M / 4M / 8M / 16M.

 Plain SGD at 4M reaches **26.51% / ppl 110.50** (`lens/runs/DATASCALE-4M-SGD.txt:151`) in **11 min 18 s** - against 28 min 23 s and 28 min 20 s for the two 4M arms under our rule tonight, both at similar load - so it is **level with our best (26.00, three seeds, `docs/history/NOGATE-4M-OPT05-SEEDS-RESULT.md:9`) at 2.51x less compute**. I predicted it would land below 26.00 and it did not: T1 failed. The defensible sentence is not 'SGD wins at 4M' (0.51 pp is inside noise) but 'our rule's advantage is a small-data effect, gone by 4M', with the seed-proof losses at 16M. Note the trade: SGD's accuracy comes with far worse calibration (ppl 110.50 vs 85.60 / 85.61 / 86.02, `lens/runs/DATASCALE-4M-OPT05-SEEDS.txt:302`).

**At 16M windows plain SGD beats our step rule by 3.72 pp, reversing the 500k result.** Matched pair, identical corpus, windows, seed, epochs and batch, only the optimiser differs: **SGD 28.30% / ASST 30.42% / ppl 80.15** against **our rule 24.58% / 26.40% / 84.47** (`lens/runs/DATASCALE-16M-NOGATE.txt`, `lens/runs/DATASCALE-16M-OURS.txt`). I predicted our rule would still win, by less than the +2.24 pp it won at 500k; the pre-registered comparator returned PREDICTION FALSIFIED. **The +2.24 pp is therefore a small-data result** and must not be quoted as a property of the optimiser. Mechanism, written down before epochs 2-3 existed and then observed: our rule's accuracy stayed flat (24.65 -> 24.49 -> 24.58) while perplexity fell 3.80, the signature of a fixed-size unit step overshooting; SGD's decaying steps climbed 27.27 -> 27.90 -> 28.30 over the same epochs. This arm also lost one concept: 35/36, `mentions_a_name` fires on 1.8% of rows (AUROC 0.9982). One seed, and this rule's own seed spread is 1.89 pp - the 3.72 pp gap exceeds it, but two seeds would settle it.

**The 4M rung reproduces to 0.10 pp - and the 8M gain beats the whole range.** Three seeds of the same 4M ungated config: **23.74 / 24.13 / 24.03%**, mean **23.97%** (computed; recorded in `docs/history/NOGATE-4M-SEEDS-RESULT.md:9`), range 23.74-24.13, seed-to-seed spread **0.10 pp** (`lens/runs/DATASCALE-4M-NOGATE-SEEDS.txt:69` for seed 1, `lens/runs/DATASCALE-4M-NOGATE-SEEDS.txt:219` for seed 2, and `lens/runs/DATASCALE-4M-NOGATE.txt:69` for seed 0); provenance 2 arms, 0 problems. Reproducibility improves with data: the 200k rung's three-seed spread is **3.07 pp** (`docs/history/DATASCALE-SEED2-RESULT.md`), twenty times wider. So the 8M result (`lens/runs/DATASCALE-8M-NOGATE.txt:235`) is above every one of the three 4M seeds by 0.38-0.77 pp - the "one more doubling pays" claim no longer rests on one seed. The same fact cuts the other way at 200k, where the 3.07 pp spread is wider than the +1.24 pp gates-off delta at 500k, so that delta stays unpublishable until gated twins exist at those seeds.

**Six epochs is the ladder's best arm, and it buys calibration more than accuracy.** The same 16M plain-SGD rung run for six epochs gives **28.61% / ppl 72.25** (`lens/runs/DATASCALE-16M-SGD-EP6.txt:227`) against three epochs' 28.30% / 80.15 (`lens/runs/DATASCALE-16M-NOGATE.txt:136`): **+0.31 pp** (inside one seed) and **7.90 ppl better**. Accuracy stops moving after epoch 3 (28.17 -> 28.46 -> 28.46 -> 28.61) while perplexity falls at every one of the six epochs, so the extra passes bought confidence, not correctness. Note the decay confound: `--lr-decay` spreads over the run, so this is six passes at a gentler decay, not six passes alone. Full write-up: `docs/history/DATASCALE-16M-SGD-EP6-RESULT.md`.

**And halving the step is our rule's trick, not a general one.** The same idea applied to the winning rule - plain SGD at 16M with `lr 0.2 -> 0.1` - gives **27.90% / ppl 91.17** (`lens/runs/DATASCALE-16M-SGD-LR02.txt:151`) against the default lr's (`lens/runs/DATASCALE-16M-NOGATE.txt:136`) 28.30% / 80.15: 0.40 pp down on accuracy (inside one seed, so 'buys nothing' rather than 'hurts') and **11.02 ppl worse**, which is not inside anything. So the +2.2 pp from smaller steps belongs to `--method ours` and must not be stated as a property of the architecture.

**Halving the step recovers 2.18 pp - and leaves the rule 1.54 pp behind SGD.** 16M windows, gates off, seed 0, our rule at `--opt-lr 0.5`: **26.76% VAL / ASST 28.85% / ppl 71.69**, concepts 36/36 (`lens/runs/DATASCALE-16M-OURS05.txt:225`). Against the same arm at `1.0` (24.58%, `lens/runs/DATASCALE-16M-OURS.txt:226`) that is **+2.18 pp**, Z1's PASS, and it confirms the overshoot mechanism written down before the arm ran: the 1.0 unit step was too large for 187,500 updates. Against plain SGD (28.30%, `lens/runs/DATASCALE-16M-NOGATE.txt:213`) the shortfall shrinks from 3.72 to **1.54 pp** - roughly 2.2 of the 3.7 was a fixable configuration error and the rest is the rule itself. The same signature reappears one level up: accuracy 26.74 -> 26.85 -> 26.76 while perplexity fell to 71.69, which is why C4 (ep3 >= ep2) failed. Because every ladder rung ran at 1.0, its absolute levels are probably depressed by about this much - deltas stand, ceilings do not.

**The step has a plateau below 0.5, not a peak.** At 4M, `--opt-lr 0.25` gives **26.78% / ppl 88.18** (`lens/runs/DATASCALE-4M-OPT025.txt:155`) against `0.5`'s 26.06% (`lens/runs/DATASCALE-4M-OPT05.txt:154`). The 0.72 pp gap is well inside this rule's **1.89 pp** seed spread, so the two settings are indistinguishable here and neither can be called the optimum. What is not in doubt is the gap to `1.0`: 23.74% (`lens/runs/DATASCALE-4M-NOGATE.txt:69`), about 3 pp below either. Practical reading: 0.5 is a safe setting, there is no demonstrated reason to halve it again, and every claim about *which* small step is best needs seeds this project does not yet have. My V1 predicted 0.25 would land below 0.5; it failed.

**One caveat that applies to every number in this table, measured at four rungs and smaller at the bottom.** Every gates-off runner at 4M and above passes `--opt-lr 1.0`, and there that step costs about **2.1-2.3 pp**: 4M 23.74 -> **26.06**, 8M 24.51 -> **26.63**, 16M 24.58 -> **26.76** (`docs/history/NOGATE-4M-OPT05-RESULT.md:6`, `docs/history/NOGATE-8M-OPT05-RESULT.md:6`, `docs/history/NOGATE-16M-OPT05-RESULT.md:6`; the 1.0 twins on `lens/runs/DATASCALE-4M-NOGATE.txt:69`, `lens/runs/DATASCALE-8M-NOGATE.txt:235`, `lens/runs/DATASCALE-16M-OURS.txt:226`). The extremes are four times apart in update count and the effect is the same size, so it is a constant handicap, not a scale effect: every level here sits ~2.2 pp below what its configuration reaches, and none should be read as a ceiling. The curve's shape survives the correction - at 0.5 the steps are +0.57 then +0.13, at 1.0 they were +0.77 then +0.07 - so the flattening is real. The best number in this ladder is therefore **26.76%**, not 24.58%. The 3-seed optimiser sweep used 0.5 (`docs/history/PUBLIC-NUMBER-AUDIT.md:73`), so it and this ladder were never the same configuration.

**At 500k the step is worth only half as much, and our small-data win gets bigger anyway.** Our rule at `--opt-lr 0.5` on 500k gives **22.97% / ppl 139.47** (`lens/runs/DATASCALE-500K-OURS05.txt:155`) against 22.05 at 1.0: **+0.92 pp**, not the ~2.2 seen from 4M up - and 500k is the noisiest rung in this project, so even that is inside its own spread. So the step effect is *not* flat across all rungs; it is ~2.2 pp where the ladder has data. The consequence that matters is the other one: at our better setting our rule still beats plain SGD at 500k, now by **3.16 pp** (22.97 vs 19.81, `lens/runs/SGD-500K.txt:66`), where the old comparison offered only 2.24. The one rung we win is won by more than the step correction explains.

**The data axis has not flattened: doubling to 8M paid more than the doubling below it.** 8,000,000 windows, gates off, seed 0, three epochs: **24.51% VAL / 26.46% ASST / ppl 87.55**, concepts 36/36 (`lens/runs/DATASCALE-8M-NOGATE.txt:235`; the concept audit 36/36 is on `:236`). The 4M rung was 23.74% (`lens/runs/DATASCALE-4M-NOGATE.txt:69`), so this doubling bought **+0.77 pp** against **+0.62 pp** for 2M -> 4M - the gain grew rather than decaying, which falsifies the expectation written into the prediction (X2 was centred below a repeat of 0.62). Path 23.46 / 24.03 / 24.51 with ppl 95.71 / 91.04 / 87.55. Two limits travel with it: the prepared mix holds ~18.4M windows, so only one more doubling is available before the axis runs out of data, and with one seed this says the axis has not turned down, not that 0.77 pp is precise (the 200k rung's three-seed spread was 3.07 pp). The machine rebooted mid-arm at 18:52; the arm resumed from its epoch-1 checkpoint (about 11 minutes lost, not 51).

**Doubling the steps was not the lever.** Six epochs at the same 4M windows reached **23.92% VAL / 25.92% ASST /
ppl 93.72** (`lens/runs/DATASCALE-4M-NOGATE-EP6.txt:73`) - **+0.18 pp** for doubling the updates from 46,875 to
93,750. The hypothesis behind that arm ("the plateau is step-limited") was falsified by its own pre-registered
threshold (W1 needed >= 24.04, got 23.92). At this rung, **doubling the data bought +0.62 pp and doubling the steps
bought +0.18 pp**, so data is worth ~3.4x what steps are worth per doubling; ppl fell the whole way (95.89 ->
93.72) while accuracy wobbled in a +-0.3 pp band. Neither closes the **11.80 pp** gap to the project's d256 record
(35.72% by position, full corpus, `docs/history/STATE.md:146`). 8M windows were then run: 24.51% (`lens/runs/DATASCALE-8M-NOGATE.txt:235`). One seed;
only the ratio of the two deltas is readable, not their sizes. Note: `docs/history/NOGATE-4M-EP6-RESULT.md`.

**The gates were part of that ceiling, and the headline was never gated.** Same 500k rung, same step rule, same
data, gates OFF: **22.05% VAL / 23.22% ASST / ppl 140.27** against the gated arm's 20.81 / 21.82 / 171.47 - and
**72 s per epoch instead of 558, 7.7x faster** (`lens/runs/DATASCALE-500K-NOGATE.txt:69`, twin at
`DATASCALE-500K.txt:392`). All four pre-registered checks passed (G1 +1.24 pp, G2, G3 mechanical 0 gate lines,
G4 36/36 concepts). The gates let the model fit the training set far harder (22.25% -> 35.20% train) and overfit
far more (train-minus-VAL gap 1.44 -> 13.15 pp) **while held-out accuracy rose** - so at this rung they were
suppressing learning that generalised. That matters beyond the rung: every ladder arm ran `--method ours` (gated),
while the run behind the **37.37%** headline prints `METHOD: standard (the old loop: plain SGD, our gates OFF)`
(`lens/runs/TIED-D512-EXT6.txt`). The project's best number therefore comes from the ungated old loop, and "our
method vs the old loop" has never been measured at a matched rung - that is the next arm. One seed, one rung, and
+1.24 pp is inside the 3.07 pp seed spread, so this is a direction, not a settled effect; the 7.7x is a measured
ratio. Write-up: `docs/history/NOGATE-500K-RESULT.md`.

**And the step rule is worth more than the gates.** Adding the third configuration - plain SGD, gates off, same
rung and seed - gives **19.81% / 20.38% ASST / ppl 221.78**, concepts only **31/36** (`lens/runs/SGD-500K.txt:66`).
The matched three-way at 500k is therefore **relgrad ungated 22.05 > relgrad gated 20.81 > plain SGD 19.81**: our
step rule is worth **+2.24 pp** over the loop this project used before **at this rung** (at 16M windows the ordering reverses - see the paragraph above), the gates cost **1.24 pp**, and plain SGD
is 2.3x cheaper per epoch while learning the least. That is awkward for the headline: **37.37% was produced by
plain SGD** on 16.9M windows in 6 epochs (`TIED-D512-EXT6.txt`), so the best number sits on the weakest-measured
step rule. The next test is that configuration at that scale - d=512, full corpus, 6 epochs, relgrad, gates off -
and it needs a **one-epoch cost probe** first, because relgrad is ~2.3x plain SGD per epoch while plain SGD already
took 1,720 s/epoch at that scale (`docs/history/STATE.md:2771`). One seed per configuration and all three deltas
sit inside the 3.07 pp seed spread: the ordering is a direction, not a settled effect. Write-up:
`docs/history/SGD-500K-RESULT.md`.

**What one d512 epoch actually costs, and a confound that blocks the obvious conclusion.** A one-epoch probe in
the headline's own configuration (d=512, `--direct --direct-mode tied`, batch 1024, lr 0.3, 16.9M windows, our
step rule, gates off) took **2,854 s** - so six epochs scale to **~4.8 h** - and reached **25.18% VAL / 26.67%
ASST / ppl 110.24**, against the headline's epoch 1 at **31.52% / 33.46% / 46.99** (`lens/runs/PROBE-D512.txt`,
headline at `TIED-D512-EXT6.txt:83`). That is **-6.34 pp** and 1.66x slower per epoch. It is **not** evidence
against our step rule: the probe's train accuracy is **21.12%** against the headline's **42.01%**, and its log
shows the step size is still the constant calibrated at d=256 (`opt_lr 0.0441256`, `--lr` unused by this rule)
while the headline ran SGD at lr 0.3. A step that is too small explains both the deficit and the slower
convergence, and this arm cannot separate that from a weaker rule - the next step is to calibrate the step size at
d=512, not to run six epochs. One epoch, one seed, and 12.19 pp below the headline: nothing here changes 37.37%.
Note: `docs/history/D512-PROBE-RESULT.md`.

The concept jump was not predicted by D1/D2, and it repeated: the audit went **20/36 at 20k windows ->
36/36 at 200k** on both seeds, counted from the AUROC rows rather than from the summary lines.

**Is the 3-epoch schedule truncating it? No.** A 6-epoch arm at 200k, seed 0, one knob changed
(`docs/history/DATASCALE-EP6-PREDICTIONS.md` written first), reached final VAL **18.43% / ppl 201.69** - a gain
of **+1.00 pp** over the 3-epoch 17.43, landing exactly on the predicted threshold, so E1 is graded **PARTIAL**
by its own wording (E2 ppl PASS). The path there was a swing, not a climb: 17.48, 17.90, 17.43, **15.13**,
**19.68**, 18.43 - and the best saved checkpoint is epoch 5 (ASST 20.83% vs 18.87% for the 3-epoch arm). So
doubling the schedule doubles the cost for +1.00 pp of endpoint and a better best-checkpoint, and this rung is
unstable epoch-to-epoch. Write-up: `docs/history/DATASCALE-EP6-RESULT.md`; the 3-epoch result is not averaged
with it.

Caveats, stated because they matter: **three seeds**, so no p-value and no invented interval - the three
values and their mean are what is published. The 20k rung's measured run-to-run spread is 1.03 pp
(`docs/history/REF-REPRO.md`), and the three seeds span 3.07 pp, i.e. seed-to-seed variation at this rung is
three times the measurement noise and is what limits precision here. The headline is unchanged - best held-out accuracy is still **37.37%**
(d=512, full corpus, 6 epochs). Checkpoints verified with `verify_wall_ab_ckpt.py`: the seed-1 arm is 1/1
clean, the parameter count off the stored arrays is 3,811,534 in both seeds, and `best.npz` equals the epoch
the log named. Write-ups: `docs/history/DATASCALE-RESULT.md` (seed 0) and
`docs/history/DATASCALE-SEED1-RESULT.md` (seed 1).

## 2026-11-25 - decorrelation FAILS its gate; custom-arch audit is PARTIAL

Source: `lens/runs/chain_run-decorr-cancel-.out` and `lens/runs/chain_run-custom-arch-direct-.out`, both rc=0.
Write-up: `docs/history/2026-11-25-decorr-and-customarch.md`.

Decorrelation penalty, bar = top-8 positive concept suppliers carry >= 80% of positive supply:

    arm              VAL ppl   VAL acc   concepts   top-8 positive supply   P1
    ctrl (lam 0.0)   953.87    7.31%     25/36      72.3%                   FAIL
    d02  (lam 0.2)   955.09    7.25%     25/36      70.7%                   FAIL

It moved concentration the wrong way and cost ppl. Positive supply also fell 236.042 -> 62.767, so the penalty spread the
margin out instead of concentrating it. Consistent with every earlier concept measurement here.

Custom-arch audit (concept honesty, 4,000 windows): direct_on 4 PASS / 4 FAIL, direct_off 5 PASS / 3 FAIL. Two concepts
fire essentially never (`mentions_art` 0.00000, `mentions_a_size` 0.00025) while scoring coin-flip AUROC.

INSTRUMENT GAP: that script never printed its concept-share or held-out accuracy lines, so its P1 and P2 are UNREADABLE
and are not inferred here. Only the audit (P3) is a result. Seventh instrument bug in the project; the script needs the fix
before it runs again.

GPU port, measured the same day: numpy 44.3 steps/s vs cupy 172.5 steps/s with BIT-IDENTICAL losses (diff 0.00e+00),
3.90x end-to-end. Now testing whether that speed becomes accuracy: `lens/scripts/run_gpu_steps.sh`
(`GPU-STEPS.json`), prediction written before running.


## 2026-11-25 - step curve: my sampler bug caused a false "collapse" verdict

First run looked like divergence after 3,200 steps (held-out 5.27 -> 7.23 at 6,400). It was my sampler cycling the same
1,000 windows forever, so the model memorised them. Fixed with an epoch shuffle over 20,000 windows; the curve then
descends cleanly: 200 6.17211, 400 5.56575, 800 5.41231, 1600 5.46428, 3200 5.25623, 6,400 5.13029. The earlier
"steps alone will not do it" verdict is WITHDRAWN. Gains were still paying at 6,400, so the next point is 25,600.
Cost on the verified cupy path: 6,400 steps in 10.3 s (624 steps/s). Write-up: `docs/history/2026-11-25-step-curve.md`.


## 2026-11-25 - LONG step curve: held-out rises after 6,400 steps because the DATA is exhausted, not the optimiser

    6,400 held-out 5.13246 | 12,800 6.39181 | 25,600 8.61263

Sampler bug is fixed here (epoch shuffle over all 20,000 windows), so this is real: 25,600 steps x batch 8 = 204,800 draws
over 20,000 windows is ~10 epochs, and the model is fitting windows instead of the task. Steps are NOT the binding
constraint at this data volume; distinct data is. That points the next work at self-verified synthetic data, not a bigger
step budget. Write-up: `docs/history/2026-11-25-step-curve-long.md`. Ninth instrument bug recorded: the verdict block read
gains keys that do not exist in this run, so its P1/P2 lines are invalid - only the raw curve may be quoted.

Chain fix the same hour: `glassnet_chain.sh` now takes an flock before spawning an agent. Six stale wrappers for two labels
had each spawned a duplicate wake and a duplicate report.


## 2026-11-25 - DATA EXHAUSTION CONFIRMED (controlled, same steps, same seed, only distinct data differs)

    pool  20,000 : 6400 4.72662 | 12800 5.71944 | 25600 7.64552   RISES
    pool 200,000 : 6400 4.68625 | 12800 4.32718 | 25600 4.20032   falls
    P1/P2/P3 all MET; gap at 25,600 steps +3.44520

Ten times more distinct data makes the same step budget improve instead of degrade. The long-run failures in this project's
history were data exhaustion being blamed on capacity, depth or optimiser. Write-up:
`docs/history/2026-11-25-data-exhaustion-confirmed.md`. Next: extend the 200k arm to 51,200 steps before any budget claim.


## 2026-11-25 - 200k pool flattens: 25,600 4.18790 | 38,400 4.15636 | 51,200 4.14550

Total gain over 25,600 extra steps: -0.04240, with interval gains 0.0315 then 0.0109 (3x collapse). Still falling but the
step budget is nearly exhausted as a lever. Growing the distinct pool moved the curve down by far more (4.72662 -> 4.18625
at 6,400 steps). ELEVENTH instrument bug: my flat-check compared last against best, and best IS last on a falling curve, so
it printed FLATTENED on numbers that were still improving. Fixed to compare interval gains. Write-up:
`docs/history/2026-11-25-data-plateau.md`. Next: capacity test (d=128 vs d=256 on the same pool and steps).


## 2026-11-25 - CAPACITY IS NOT THE CONSTRAINT (fixed rerun, the earlier one was void)

    d=128  5,476,816 params : 25,600 4.20204 | 51,200 4.12436
    d=256 19,340,240 params : 25,600 4.18339 | 51,200 4.14131
    P1/P2 NOT MET, FALSIFIER FIRED - 3.5x the parameters changed held-out by 0.017, the same size as GPU run-to-run noise.

Levers ranked by measured effect: distinct data 3.445 > step budget 0.042 > width -0.017. Model size is closed as an avenue
at this scale; the remaining hours go to generating distinct verifiable data. Write-up:
`docs/history/2026-11-25-capacity-not-the-constraint.md`.


## 2026-11-25 - data scale still pays at 5x, and the harness now exists

    200,000 pool: 25,600 3.92173 | 51,200 3.79662  (2.05 epochs)
  1,000,000 pool: 25,600 4.00662 | 51,200 3.73593  (0.41 epochs)  <- better by 0.0607 despite 5x less exposure

Absolute values are NOT comparable with this morning's runs (different held-out token range); only within-run comparisons
hold, which is why lens/harness.py now owns one fixed split. 8 regression assertions all pass. Bug 9 recurred in
exp_data_scale.py's inherited verdict block (KeyError 6400 after valid numbers) - the argument for moving every experiment
onto the harness rather than copying scripts forward. Write-up:
`docs/history/2026-11-25-data-scale-and-harness.md`.


## 2026-11-25 - the fair data test: 1M pool beats 200k by 0.485 at equal epochs

    200,000 pool:  50,000 steps (2.00 epochs) -> 4.23065
  1,000,000 pool: 250,000 steps (2.00 epochs) -> 3.74519   (difference -0.48546)

Equal-steps comparisons were biased against bigger pools (1M was at 0.41 epochs when it "won" by 0.0607). Matched exposure
makes the effect 8x larger. Both arms share one harness-owned held set, so these two numbers are comparable with each other
and with nothing else. Write-up: `docs/history/2026-11-25-epoch-fair.md`.


## 2026-11-25 - coverage price REPLICATED: 1,600 matched examples = 90.9% +/- 1.4

    3 seeds (11,12,13), independent data and init, one shared held-out set of 500 pairs per class, 24,000 steps:
      seed 11  100 -> 30.0%   400 -> 56.8%  1600 -> 89.8%
      seed 12  100 -> 31.2%   400 -> 50.2%  1600 -> 92.8%
      seed 13  100 -> 25.6%   400 -> 51.4%  1600 -> 90.0%
    monotone on every seed; falsifier did not fire. `lens/runs/COVERAGE-SEEDS.out`

The one number in this project a data budget can rest on. Width failed twice, hints and trace slots failed, curated boundary
examples hurt by 46.8 points, steps alone bought 0.042. Replay solves forgetting (93.5 points lost -> 2.5). Write-up:
`docs/history/2026-11-25-coverage-replicated.md`.


## 2026-11-25 - FORGETTING SOLVED: replay cuts a 93.5-point loss to 2.5

Mastery gate passed (task A at 94.8% before task B began), held-out operand pairs, exact-match scoring, 24,000 steps per task:

    arm                        A before   A after    lost      task B
    plain backprop                94.8%      1.2%   93.5 pts    98.0%
    + replay                      95.0%     92.5%    2.5 pts    95.8%
    + replay + consolidation      95.0%     91.8%    3.2 pts    92.0%
    frozen core, readout only     95.0%      0.2%   94.8 pts    91.2%

Teaching one new skill destroyed a mastered one; replaying old examples during the new task preserves it for 2.2 points of
new-task cost. Consolidation added nothing and freezing the trunk did not save the old skill - the readout is where the answer
is produced. `lens/runs/FORGETTING.out`, `docs/history/2026-11-25-replay-stops-forgetting.md`.

## 2026-11-25 - replay buffer ladder: 1,024 examples clear the 80% bar

Two seeds each, same tasks and steps:

    buffer   retention   worst seed   task B
    none        0.8%        0.5%       98.4%
    128        23.5%       22.4%       97.1%
    512        75.9%       74.7%       96.2%
    1024       88.4%       87.6%       96.4%
    2048       96.4%       96.3%       97.0%
    4096      100.0%       97.9%       96.2%

Continuous learning costs roughly a quarter of the old task in memory, not all of it. `lens/runs/REPLAY-BUFFER.out`,
`lens/runs/REPLAY-BUFFER2.out`.

## 2026-11-25 - PATTERN CARDS: 28 of 256 units honestly named, 115 labelled as mixed

Model at 90.8-91.2% held-out. Unit 34 scores **AUROC 1.000** for `units_carry` and survives all three honesty steps (exact
examples 100%, FRESH examples of the same concept 100%, other concepts quiet 96%); unit 179 does the same for `tens_carry`
(0.997). With exclusivity required, **28 of 256 units (10.9%)** earn a name and **115 are labelled "ranks X first but also
responds to Y and Z"**. Reproduced twice (10.9% and 10.9%). `lens/patterns.py`, `lens/runs/PATTERN-CARDS.json`.

## 2026-11-25 - CORRECTION: AUROC naming over-claimed; 36.7% becomes 10.5%

The first naming count used AUROC alone and reported 94 of 256 units (36.7%). Requiring exclusivity as well gives 27-28 of 256
(10.5-10.9%). Adding 18 more computable concepts produced **no** additional honest names, so the earlier claim that
transparency scales with the concept list is **withdrawn**. `docs/history/2026-11-25-naming-bar-corrected.md`.

## 2026-11-25 - sparsity halves superposition, does not buy names

    arm      held-out acc   honest names   mixed units
    none        91.0%        28 (10.9%)       117
    l1          88.2%        33 (12.9%)        63
    topk        76.2%         1 (0.4%)        129

L1 halves mixed units for 2.8 points of accuracy and barely moves naming; hard top-8 destroys both. A unit can stop being a
mixture and still not be one concept. `lens/runs/EXCLUSIVITY-PRESSURE.json`,
`docs/history/2026-11-25-sparsity-reduces-mixing-not-naming.md`.


## 2026-11-26 - the brain ideas in the training loop COST loss and accuracy at 8,000 vocabulary (3 seeds)

    arm     held-out loss        accuracy        distinct predicted tokens
    plain   5.4407 +/- 0.0149    14.22 +/- 0.23%     23
    brain   6.9035 +/- 0.0243    11.53 +/- 0.49%    153

Brain ideas = 12 named concepts trained as outputs from step one, replay of half of every batch, coverage-stratified draws.
Same architecture (concept layer + direct route, tied embeddings), same fresh-example budget, three seeds each. The method pays
**1.46 nats and 2.68 accuracy points** for six times the output variety, with standard deviations of 0.015-0.024 nats, so it is
not seed noise. An earlier single-seed gain of +0.0837 nats at 2,000 vocabulary **did not replicate** and that claim is
withdrawn. `lens/runs/BRAIN-METHOD.json`, `docs/history/2026-11-26-brain-method-fails-at-scale.md`.

## 2026-11-27 - addition is now COMPUTED, not looked up

A learned column cell, 1,067 parameters, hand-written gradients checked against finite differences to **1.058e-09**:
it sees only two one-hot digits plus the carry arriving from the previous column, and outputs that column's sum digit
and the carry leaving it. Applied units-then-tens, that is addition.

* trained on a random **half** of the 10,000 sums 0+0 to 99+99, tested on the other **half it never saw**: **100.00% exact, zero misses**
* re-loaded from the saved checkpoint and scored over the whole space: **10,000/10,000 = 100.00%**
* for contrast, the language model states sums in its own text and gets **92 of 2,000 = 4.6%** right, with subtraction **0/46**

Two hypotheses were closed on the way, both by pre-registered falsifiers: a scaled numeric digit input instead of one-hot scored
**52.33%** on unseen digits (one-hot 55.00%) and therefore did not explain anything, and the earlier 55.00% was an artefact of
demanding extrapolation to unseen **digits** rather than unseen sums.

`lens/calc_add.py`, `lens/calc_pairsplit.py`, `lens/runs/calc_pairsplit.npz`.

### The cell composes: 100.00% on addition it was never trained for

The same 1,067-parameter cell, trained **only** on two-digit operands, is applied column by column with the carry chained
into the next column. No retraining. Tested on 1,000 random sums at each length:

| operands | exact |
|---|---|
| 2-digit | 100.00% |
| 3-digit | 100.00% |
| 4-digit | 100.00% |
| 5-digit | 100.00% |
| 6-digit | 100.00% |

**5,000/5,000 = 100.00%** overall (prediction was >= 95.00%). A lookup table cannot produce 48372 + 91654, because that sum was
never in its training data; a digit-plus-carry mechanism can, because every column is the same 24-number problem.
`lens/calc_long.py`, `lens/runs/calc_pairsplit.npz`.

### Subtraction composes too: 100.00% on 3-6 digits

The borrow cell needed the borrow supervised at **every** column, not just the first. Training on whole 2-5 column subtractions,
with intermediate borrow bits carrying a loss, took composed 3-6 digit subtraction from **66.14%** to **4,000/4,000 = 100.00%**
(prediction was >= 95.00%).

A target bug of mine surfaced on the way and is worth recording: the higher columns were being trained against
`(a//10^c - b//10^c) % 10`, which is wrong as soon as a borrow crosses a column - `12 - 5` gave the tens column a target of 1
instead of 0. Until it was fixed the same arm measured 16.43%.

Honest caveat: the two-digit-only arm ran 8,000 steps and this arm 12,000, so steps differ as well as the supervision change.
`lens/calc_sub_chain.py`, `lens/runs/calc_sub_chain.npz`.

### Multiplication: 100.00%, and the cell's own truth table was the reason it had stalled

The multiplication cell now computes exactly: **2x2, 3x3 and 4x4 digit products, 500/500 each = 1,500/1,500 = 100.00%**
(prediction was >= 95.00%; the earlier version scored 8.40%).

Two findings got it there, both from measuring instead of guessing:

* The cell's job is a table over `(digit, multiplier-digit, carry)` - **exactly 900 possible inputs**. Training had only ever shown it
  carries that arise naturally in real products, so **443 of its 900 inputs were supervised by nothing**, and reading out its whole
  truth table gave **457/900 = 50.78%**. Supervising all 900 exhaustively is what fixed it. Longer training had changed nothing at
  all: 12,000 and 80,000 steps produced *identical* scores (87.20 / 79.00 / 66.00), which is what pointed away from step count.
* The class range had to reach **0..90**, not 0..81: a natural carry never exceeds 8, but the alphabet does - `9x9+9 = 90`.

`lens/calc_mul2.py`, `lens/runs/calc_mul2.npz`.

### Division: 100.00% - all four operations now computed, none looked up

Long division runs **left to right** with a running remainder, so unlike the column passes it needs a joint answer: given a divisor,
the remainder so far and the next digit, what is this quotient digit **and** the new remainder? Learned as one joint class, which
prevents the two from disagreeing.

* **truth table: 450/450 = 100.00%** of every input the algorithm can actually be in (divisor 1-9, remainder below the divisor,
  next digit 0-9 - a remainder at or above its divisor is impossible, so 450 states, not 810)
* **composed: 2,000/2,000 = 100.00%** on 1, 2, 3, 4 and 6-digit dividends with one-digit divisors, **quotient and remainder both exact**

Scope stated plainly: **one-digit divisors**. Multi-digit divisors enlarge the alphabet and get their own arm rather than a borrowed
number. Two of my own bugs surfaced here and were caught by the run refusing: the grid I first trained on contained 360 impossible
states, and the joint class needed 100 slots rather than 90 because a quotient reaches 9 when the divisor is 1.

`lens/calc_div.py`, `lens/runs/calc_div.npz`.

### The four cells used as one calculator: 1,949/1,949 = 100.00% on statements the model gets 4.6% of

Routing every true arithmetic statement from held-out corpus text to the matching verified cell:

| operator | correct |
|---|---|
| `+` | 612/612 = 100.00% |
| `-` | 419/419 = 100.00% |
| `*` | 451/451 = 100.00% |
| `x` | 178/178 = 100.00% |
| `/` | 289/289 = 100.00% |
| **in scope** | **1,949/1,949 = 100.00%** |

Of 2,000 extracted statements, **51 fell outside what is proved** - multi-digit divisors, and subtractions with a negative result - and
they are **counted separately, not folded into the total**. Total parameters across the four cells: **18,517**.

Honesty about the comparison: the language model's own probe scored **92/2,000 = 4.6%**, but its extraction is not proven to be the
same item set (my extraction yields 612 additions; the probe's saved breakdown records 184 for `+`), so these are reported side by
side and **not** as a paired head-to-head.

`lens/calc_answer.py`.

### The training corpus states wrong arithmetic 12.0% of the time

A deterministic tool now finds expressions in free text and evaluates them with the four verified cells
(`lens/calc_tool.py`): on held-out corpus text it evaluated **3,159** expressions and **labelled 848 refusals** rather than guessing
(negative subtraction, multi-digit divisors, inexact division).

Auditing the same text instead of answering it turned up something bigger. Of **2,474** statements where the corpus asserts a result:

| | count |
|---|---|
| tool agrees with the corpus | 2,176 (87.95%) |
| disagreements | **298 (12.0%)** |
| of the disagreements, the **tool** equals true arithmetic | **295 / 298** |
| of the disagreements, the **corpus** equals true arithmetic | **0 / 298** |

The corpus asserts, verbatim: `5 x 120 = 180`, `5 x 120 = 60`, `40 - 40 = 48`, `5 - 5 = 14`, `4 + 229 = 394`, `100 - 4 = 92`.

**12.0% of the arithmetic this model was trained to imitate is wrong.** It was not failing at a solvable task - the teacher's
arithmetic is corrupt, and that is a property of the data, measurable without the model at all.

### Repairing the corpus tripled in-domain accuracy, replicated over three seeds

The training corpus was corrected in place by the verified calculator (82,072 provably-wrong statements, 22.7% of the 361,252
provable ones). Same model, same concepts, same recipe, same seeds - one variable changed:

| | original corpus | corrected corpus |
|---|---|---|
| MATH-500, per seed | 3.2 / 2.4 / 2.2 | 2.2 / 2.4 / 1.6 |
| MATH-500 mean | **2.6%** (39/1500) | **2.1%** (31/1500) |
| in-domain, per seed | 1.7 / 0.7 / 0.3 | 3.0 / 3.3 / 1.7 |
| in-domain mean | **0.9%** | **2.7%** |

In-domain answers **tripled and every corrected seed sits at or above every original seed**. MATH-500 moved the other way (2.6% ->
2.1%), which is inside the spread those same seeds already showed, so it is reported as unchanged rather than as a gain.

Absolute level is still a floor: 2.1-2.7% on a benchmark where guessing is near 0. That is the honest size of a real effect.

## 2026-12-09 - at the shipped 0.5 cut the dense arm names 0 of 40; at each unit's own cut it names 22, and 13 of those survive out of sample

The naming count this project quotes is taken at one fixed cut, `h > 0.5`, for every unit. Round 70's pre-registered
question was whether the dense arm's missing names are a property of the representation or of that cut. It is now
measured, on the trainers' own held-out draw (the first 4,000 val windows, 42 concepts, 40 scored).

| arm | b | R^2 | names at 0.50 | names at each unit's own cut | threshold fitted on half the windows, scored on the other | accuracy (ASST) |
|---|---|---|---|---|---|---|
| `densconmatch_s0` | 0.260 | 0.865 | **0 of 40** | **22 of 40** | **13 of 40** | 58.62% |
| `denscon20_s0` (ep30) | 0.988 | 0.860 | **34 of 40** | **38 of 40** | **32 of 40** | 17.14% |

A "name" is precision >= 0.5 and recall >= 0.5; b and R^2 are the firing-law fit `fires = a*support^b` for that arm;
the input baseline is 1.000 for all 42 labels; 25 of the 40 units have at least 30 positives. At the other fixed cuts
{0.30, 0.70, 0.90} the counts are 2 / 0 / 2 for the dense arm and 34 / 34 / 34 for the sparse arm.

So the cut is not the whole story, and it is not nothing either. The dense arm goes from 0 to 22 names when each unit
gets its own threshold - but 22 is measured on the same windows that chose the thresholds, and when the threshold is
chosen on half the windows and scored on the other half it is 13. The sparse arm's names survive that test (34 -> 32).
**We are therefore not retracting "the dense units do not name their concepts" this round**: the number that would
justify shipping a per-unit threshold file does not transfer out of sample, and shipping it on 22 would be the eighth
instrument in this project reporting a strong reading it had not earned.

Two instrument defects were found and fixed before any number above was quoted, both in committed scripts
(`lens/scripts/think70_dump.py`, `lens/scripts/think70_calib.py`). (1) A random 4,000-window subset is not the
audit's sample - the trainer audits `Xva[:4000]` (`lens/runs/_tmp/train_chat_prefix3_density.py:1259`); against the
right draw each arm's fire rates reproduce its own audit to 0.00000. (2) The sparse arm's published audit came from
the epoch-30 model, while the file named `denscon20_s0_best.npz` is epoch 26 (best val 0.1749 at ep26 against 0.1714
at ep30) and disagrees with that audit by up to 0.19 in fire rate. Re-auditing that arm from `_best` measures a
different model.

### MASS70 - is `b` a routing quantity? No: the scale comes from the trunk (2026-12-09)

Pre-registered as round 70 C2 (PLANS.md §421) with the G423 branch written at 13:48, before any number existed.
Weights only, no forward pass, no GPU: `lens/scripts/think70_mass.py` -> `lens/runs/THINK70-MASS.json`.

For every chat arm that has both `*_best.npz` and `*_replies.json` (357 arms), per unit: answer-layer row L1 mass
`sum|W_k|`, row max, nnz; and the arm's own audit `fires`/`precision`/`recall`, from which support is recovered exactly
(`support = precision*fires/recall`, no forward pass). Then Spearman(mass, fires/support) within each arm, and each
arm's own `b` refitted (OLS of logit fires on logit support) so nothing is quoted from a table (G427). 114 arms have
>= 3 scorable units; the rest have a unit with recall 0 or a boundary fire rate, where support is not recoverable.

| check | result | branch |
|---|---|---|
| Spearman(mass, fires/support) >= +0.50 | **1 of 114 arms** | G423 upper branch NOT taken |
| Spearman(mass, fires/support) <= +0.20 | **111 of 114 arms** (median **-0.275**) | G423 lower branch FIRES |
| the two arms that carry the name gap | densconmatch_s0 **-0.86** (b 0.283); denscon20_s0 **+0.12** (b 0.952) | - |

**G423 verdict: R-c is wrong.** Row mass does not route the firing exponent; where it correlates at all it correlates
*negatively* (heavier answer rows fire less per unit of input support). The scale that sets `b` comes from the trunk,
not from the readout, so no row-mass-cap arm is funded and the next spend is CON200 (C3) or a loss term.

Refit cross-check against the published table: b 0.283 vs 0.260 (densconmatch) and 0.952 vs 0.988 (denscon20), i.e.
within 0.03 - the two instruments measure the same object, the residual is eps clamping and audit rounding.

Pooled order, quoted with its confound: over the five 419.3 arms the order is monotone **-1.00** (mean row mass 40 ->
b 0.95, 2,804 -> 0.32, 4,478 -> 0.29, 4,576 -> 0.28, 7,090 -> 0.23), but pooled over all 114 arms it is **+0.39**,
because arms from different concept modules and vocabulary widths share the x-axis. The five-arm order is a within-family
fact; the 114-arm pool is confounded and is not evidence either way.

## 2026-12-09 - full vocabulary coverage costs 28.72 points: 8,400 wires reach 29.90% ASST against 2,980 wires at 58.62%

The pre-registered question (round 72, C1 / gate G435) was whether letting every concept own ~200 words - enough
wires that all 6,256 vocabulary words are reachable - is cheap enough to keep. It is not.

| arm | wires (nnz) | words per concept | reach | in-degree | ASST ep30 |
|---|---|---|---|---|---|
| `denscon200_s1` | **8,400** | 200 | **6,256 / 6,256 = 100.00%** | 1.3427 | **29.90%** |
| `densconmatch_s0` | 2,980 | 2,980 | - | - | **58.62%** |

Same seed, same 356,940 train windows, same trunk, same target mask; the two arms' own `args` dicts differ in exactly
`density_topk_concepts` (200 vs 2980) and `density_partition` (on vs off). **58.62 - 29.90 = 28.72 points**, against a
pre-registered floor of 23.6 for "coverage is expensive" - so branch 2 of G435 fires and the 3 h 15 m arm is reported
as a cost, not a candidate. Its held-out ASST was flat from ep24 to ep30 (28.87 / 29.42 / 29.45 / 29.27 / 29.84 /
30.01 / 29.90), so the number is not a late upturn being cut short.

What it does not say: the 28.72 is the **joint** cost of owning 200 words *and* forcing coverage - no arm moves one knob
alone. And the cost is not only in the language: the names go too. A naming audit run afterwards on the same epoch-30
checkpoint (`lens/scripts/audit_names_density.py`, 4,000 of 7,130 held-out windows, the trainer's own audit size) applies the
registered parameter-free gate - top-`k` windows with `k` = that concept's own positives, **precision >= 0.5 and lift >= 1.25**
(PLANS §431.5) - and the full-coverage arm names **14 of the 24 concepts that have at least 30 positives**, against **19 of 25**
for the matched 2,980-wire arm on the same gate. The shipped 0.5 cut names 32 of 42, reproducing the trainer's own audit
exactly, so the instrument agrees with the arm's own report before it disagrees with the arm's story. The firing law moved as
well: `logit(fires) = 0.3169 * logit(support) - 1.2749`, R^2 **0.155** against 0.79-0.88 on the earlier six arms, and the
pre-registered intercept 0.70-0.95 was **missed in sign** (-1.27). An earlier version of this audit, gated on lift alone,
reported 23 of 24 and was wrong: lift alone passes a rare concept at precision 0.30, which is a name that fires mostly wrong.
Sources: `lens/runs/NAME-AUDIT-denscon200_s1.json`, `lens/runs/NAME-AUDIT-denscon200_s1_ep30.log`,
`lens/runs/chat/denscon200_s1_history.jsonl:30`,
`lens/runs/chat/densconmatch_s0_history.jsonl:30`, wire/reach/in-degree census in
`lens/runs/chat/DENSITY-CONCEPTS200-S1-LOG.txt` (19:33:22), method and void checks in
`docs/history/CON200-S1-RESULT.md`.
