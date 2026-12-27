# The short-answer stopping ladder (2026-12-26)

Follow-up to `docs/history/SHORT-SFT-COLLAPSE.md` (the lr 5e-5 arm on the 61%-numeric
SHORT pool, held-out CE 3.7275 -> 3.4172 -> 7.3423, gate stop_by_eos 3/5 loops 2/5 on
final.pt, best.pt 2/5 loops 3/5).

Question this run answers: the chat model looped for 64 tokens and never emitted `<eos>`.
Is that fixed by (a) a conversational pool, (b) the learning rate, (c) the EOS loss weight,
(d) the answer length, or (e) none of them?

## Method held constant in every arm

* Base checkpoint: `lens/runs/roll-CLEAN-CHAT-100M/best.pt`.
* Trainer: `train_pool.py` (100M, POOL_EOS_W env, ChatPool).
* Held-out val: the SAME 16 chat rows every time (`POOL_VAL_FROM=data/pool_short/chat_short.jsonl`,
  the failed arm's pool), so baseline 3.7275 is the same number in every row of the table.
* Speech gate: `eval_speech.py` on `best.pt` of the arm (5 fixed questions, greedy, 64 tokens).
* Each arm's gate criterion was pre-registered in its chain script header BEFORE the arm ran.
* All logs in `lens/runs/short_conv*_sft.log` and `lens/runs/short_conv*_gate.txt`;
  every arm's CE history in `lens/runs/roll-CLEAN-<ARM>-100M/pool_meta.json`.

## Measured ladder

| arm (lens/runs/roll-CLEAN-...-100M) | pool | lr | steps | EOSW | held-out CE best (step) | CE end | stop_by_eos | loops |
|---|---|---|---|---|---|---|---|---|
| SHORT (prior)   | short 28,497 (61.3% numeric) | 5e-5 | 4000 | 1 | 3.4172 (249) | 7.3423 | 3/5 (final) / 2/5 (best) | 2/5 / 3/5 |
| SHORTCONV      | conv 23,115 (ans med 26) | 3e-5 | 1500 | 1 | 3.5892 (249) | 5.3093 | 0/5 | 5/5 |
| SHORTCONV-LR5E6    | conv | 5e-6 | 1000 | 1 | 3.2965 (749) | 3.3107 | 1/5 | 2/5 |
| SHORTCONV-LR5E6B   | conv, from LR5E6 best | 5e-6 | 2500 | 1 | 3.3745 (249) | 3.8919 | 0/5 | 5/5 |
| SHORTCONV-EOSW4    | conv | 5e-6 | 750 | 4 | 3.2608 (749) | 3.2608 | 2/5 | 4/5 |
| SHORTCONV-EOSW16   | conv | 5e-6 | 750 | 16 | 3.2495 (749) | 3.2495 | 2/5 | 3/5 |
| SHORTCONV-CAP24    | cap24 10,881 (ans med 10, max 24) | 5e-6 | 750 | 4 | **3.1067 (749)** | 3.1067 | **3/5** | **0/5** |
| SHORTCONV-CAP24B   | cap24, from CAP24 best | 5e-6 | 750 | 4 | 3.1557 (249) | 3.1803 | 3/5 | 2/5 |
| SHORTCONV-CAP24-EOSW16 | cap24 | 5e-6 | 750 | 16 | **3.0700 (749)** | 3.0700 | 2/5 | 1/5 |

## What each variable did

1. **Pool composition** (numeric -> conversational): did NOT fix it. At lr 3e-5 the conv pool
   got worse than the numeric one at the same point (3.5892 vs 3.4172 at 249) and both diverged.
2. **Learning rate**: lr 5e-6 is the only setting where held-out CE DECREASES and stays down
   (3.7275 -> 3.2965 over 1000 steps, vs 3e-5 and 5e-5 both peaking at step 249 then rising).
3. **Spending more steps**: does NOT help, at any lr tried. LR5E6B (+2500 from 3.2965) went
   3.3745 -> 3.8919; CAP24B (+750 from 3.1067) went 3.1557 -> 3.1803. 750 steps at lr 5e-6 is
   the ceiling on both pools.
4. **EOS loss weight** (`POOL_EOS_W`): CE improves monotonically 1 -> 4 -> 16 on the 23k pool
   (3.2965 -> 3.2608 -> 3.2495) and 4 -> 16 on cap24 (3.1067 -> 3.0700), but stop_by_eos does
   NOT rise monotonically (cap24: 3/5 at EOSW=4, 2/5 at EOSW=16).
5. **Answer length cap (24 tokens)**: the biggest single win. CE 3.2495 -> 3.1067, loops 4/5 -> 0/5,
   stops 2/5 -> 3/5 at EOSW=4. The failing probes before the cap were exact-repeat loops on long
   templated answers; capping answers removes the template material to loop on.

## Verified mechanics (not assumed)

* `<eos>` encodes to token id 2 (`BPETokenizer.encode("<eos>") == [2]`).
* `rl4_dense.sample_rows` stops ONLY on `nt == 2` (rl4_dense.py:136).
* `train_pool.py:138` weights id-2 targets by `POOL_EOS_W` (default 1.0).

## Honest verdict on the pre-registered gate

Gate used by every arm: PASS = held-out CE below the previous best AND stop_by_eos >= 4/5 AND
loops <= 1/5. **No arm passed.** Best by gate is SHORTCONV-CAP24: CE 3.1067 (passes the CE clause),
stop 3/5 (fails the 4/5 clause), loops 0/5 (passes).

The two probes it still does not stop on are "Tell me about dogs" (writes a templated
"most popular movies ..." sentence) and "What is the capital of France?" ("Francement of ...").
The model stops when it has a short answer and writes when it does not.

**Bug found while chasing the France probe:** the pool builder's length filter rejected any
answer under 3 BPE tokens, and `"Paris"` is 2 tokens - so the hand-written FACTS row
`What is the capital of France? -> Paris` (present in build_short_pool.py's FACTS all along)
was silently dropped from the conversational pool. Rebuilding with `min_tok=1` for the
hand-written rows gives facts 50/50 (was 43) and smalltalk 12/12 (was 10): `grep 'capital of
France' data/pool_short_conv24/chat_short_conv24.jsonl` -> 1 row. The rebuilt pool
(10,890 rows) is in the CAP24C arm; that row is also gate probe 5, which is disclosed in the
arm's script header. "Tell me about dogs" is still not a pool row (29 rows mention dogs, none
is that question).

## Reproduce

    bash short_conv_cap24_chain.sh     # the best arm: 750 steps, lr 5e-6, EOSW=4, cap24 pool
    /home/yahya/hermes-env/bin/python eval_speech.py lens/runs/roll-CLEAN-SHORTCONV-CAP24-100M/best.pt
    /home/yahya/hermes-env/bin/python eval_pool_stop.py lens/runs/roll-CLEAN-SHORTCONV-CAP24-100M/best.pt

## 3-seed check of the best recipe (2026-12-26)

Pre-registered: recipe counts as robust only if >= 2 of 3 seeds (POOL_SEED 31/32/33, same pool,
750 steps, lr 5e-6, EOSW=4) reach stop_by_eos >= 4/5 and loops <= 1/5 with held-out CE < 3.7275.
Sources: lens/runs/short_conv_seed31_gate.txt, _seed32_gate.txt, _seed33r_gate.txt
(seed 33 re-run after Disk 4 was freed: short_conv_seed33r_chain.sh, roll-CLEAN-SHORTCONV-SEED33R-100M/best.pt
401,458,733 bytes, same pool 10,890 rows and baseline 3.7275 as seeds 31/32).

| seed | CE @749 | stop_by_eos | loops | note |
|------|---------|-------------|-------|------|
| 31   | 3.1740  | 1/5         | 3/5   | identical to CAP24C - deterministic stream confirmed |
| 32   | 3.1498  | 2/5         | 2/5   | |
| 33   | 3.2073  | 1/5         | 1/5   | re-run 2026-12-26 11:19 (distinct_first_tokens 4/5); first attempt crashed saving best.pt when Disk 4 was 100% full |

VERDICT: FAIL (0 of 3 seeds reach stop >= 4/5 and loops <= 1/5; the CAP24 3/5-stop result was a single draw).
Seed spread in best CE: 3.1498-3.2073 (mean 3.1770).

## Root-cause check on the base model (2026-12-26 11:49)

The 3-seed FAIL above is not a property of the stop-ladder recipe only - the BASE model it
was fine-tuned from never stops either. Same 5 probes, same eval_speech.py, greedy:

    /home/yahya/hermes-env/bin/python eval_speech.py lens/runs/roll-CLEAN-CHAT-100M/best.pt
    -> lens/runs/eval_speech_CHAT100M_base_1126.txt
    VERDICT: stop_by_eos 0/5 | loops 1/5 | distinct_first_tokens 4/5

Every answer is a long templated sentence cut at 64 tokens ("I can help you with your
question: 1. **Choose a lot of time...", "Sure, here's a lot of dogs that are both dogs and
dogs..."). The base checkpoint reports best_val 2.2775 on pool10M (pool_meta.json) and no
short direct answers. So stop_by_eos and looping are symptoms of what the base SFT pool
teaches (long, templated text), not a knob the 750-step short-conv arm can supply: the
CAP24/31-33 arms did move it (0/5 -> 1-2/5 stops, 1/5 -> 1-3/5 loops) but nowhere near 4/5.
Next lever: the base pool itself needs short direct answers for these question classes
(written fresh, not the 5 gate probes), before the stop ladder gets any further runs.

## Base pool answer-shape measurement (2026-12-26 12:02)

Tool: `pool_answer_stats.py` (new, root). Source file: `lens/runs/pool10M_answer_stats.txt`.
Pool: `data/pool10M/pool.jsonl`, 13,546 rows, 11,639 with `<assistant>` (openwebtext has 0).

    answer ends <eos>                10,462 / 11,639  (89.9%)
    answer tokens                    median 227, p25 125, p75 398, p90 615, max 2,896
    answers <= 24 tokens                345 / 11,639  (3.0%)
    answers <= 24 tok AND end <eos>     327 / 11,639  (2.8%)
    answers that are themselves a question   932  (8.0%)

Per source (rows / answers / end-eos / <=24 tok+eos):
    smol-magpie-ultra  1971 / 1971 / 1971 /   1
    oasst2             3553 / 3553 / 2376 / 159
    orca-math          6115 / 6115 / 6115 / 167
    openwebtext        1907 /    0 /    0 /   0

Probe-class user questions present in the pool, and how many carry a short (<=24 tok, ends <eos>)
answer:
    name        64 rows,  9 short     (9/64)
    greeting    24 rows,  4 short
    tell_about  46 rows,  1 short
    arith     1034 rows, 17 short
    capital     12 rows,  1 short

Reading: the base pool teaches long answers (median 227 tokens) and only 2.8% of its answers are
short and terminated. On the four probe classes other than arithmetic it has at most 1-9 short
answers total, so "the base never stops" (previous section, stop_by_eos 0/5) is a data property.
Next lever confirmed: fresh short direct-answer rows for these question classes added to the pool,
not another short-conv arm on the unchanged base.


## Base-pool fix: base pool + fresh short direct-answer rows (2026-12-26 12:19)

Tool: `build_shortbase_pool.py` -> `data/pool10M_shortbase/pool.jsonl`
(build log `lens/runs/shortbase_pool_build.txt`, meta `data/pool10M_shortbase/meta.json`).

    base rows 13,546 (10,000,129 tok)  copied BYTE-FOR-BYTE (checked identical)
    new rows   1,555 (27,316 tok)      src "short-direct", 11.79% of assistant rows
    new answer tokens: median 4, p90 16, max 23 (cap 24); every answer ends <eos>
    classes: greeting 319, arith 572, tell_about 312, capital 126, fact 125, name 101
    none of the 5 eval_speech gate probes verbatim (1 prefix collision
    "Tell me about dogs and cats." dropped; gate_probes_present [])

Arm (`shortbase_chain.sh`): continue from roll-CLEAN-CHAT-100M/best.pt (log reproduces the
baseline held-out chat CE 2.2775), 3000 steps, lr 1e-5, POOL_EOS_W=1 (no extra EOS weight -
the pool itself now carries the short+<eos> answers), POOL_SEED=1,
POOL_VAL_FROM=data/pool10M/pool.jsonl so the held-out val is IDENTICAL to the base run.
train_pool.py TRACK_OF gained "short-direct": "chat".

PRE-REGISTERED GATE (written before the run, 12:19 IST):
  pass iff stop_by_eos >= 4/5 AND loops <= 1/5 on eval_speech.py's 5 probes
  AND held-out chat CE <= 2.3775 (base 2.2775 + 0.10). Otherwise FAIL.
Run started 2026-12-26 12:19 IST -> lens/runs/roll-SHORTBASE-100M,
log lens/runs/shortbase_sft.log, gate lens/runs/shortbase_gate.txt.


### Result (2026-12-26 12:55, `lens/runs/shortbase_gate.txt`)

    VERDICT: stop_by_eos 1/5 | loops 0/5 | distinct_first_tokens 3/5
    held-out chat CE best 2.2587 @ step 1749 (baseline 2.2775 -> -0.0188)

GATE: **FAIL** - stop_by_eos 1/5 against the pre-registered >= 4/5 (loops passed at 0/5, CE passed).
Only "What is 2 + 2?" stopped (10 tokens, "The number of ways to choose 2 is 2?"). The other four probes
are still 64-token rambles; the greeting/name/capital/tell_about classes did not pick up the short rows.
fuel: 1,555 short rows = 11.79% of assistant rows = 1,555/7,079 = 22.0% of the chat track in train_pool.py.
So a fifth of the chat samples being short did not move four of five classes over 3,000 steps at lr 1e-5.
Side observations: loops 1/5 -> 0/5 at no CE cost, and train_pool.py wrote pool_meta.json with a hardcoded
"pool": "pool10M" even though POOL_PATH was the shortbase pool (fixed to write POOL; the label in
lens/runs/roll-SHORTBASE-100M/pool_meta.json was corrected and annotated).
Next lever: the short-direct share of the chat track (22% -> ~50%) or EOS weight on the short rows, with the
same pre-registered readings. Arm: `shortbase_chain.sh`, 3000 steps, lr 1e-5, EOSW=1, POOL_SEED=1.


## Base-pool fix v2: short-direct share of the chat track 22% -> 48.8% (2026-12-26 13:2x)

Tool: `build_shortbase2_pool.py` -> `data/pool10M_shortbase2/pool.jsonl`
(build log `lens/runs/shortbase2_pool_build.txt`, meta `data/pool10M_shortbase2/meta.json`).
Same class generators as v1 (`build_shortbase_pool.py`), each called several times with the same rng
(CALLS greeting 8 / name 8 / tell 8 / arith 4 / capital 6 / fact 6) so fresh question-answer combos appear.

    base rows 13,546 (10,000,129 tok)  copied BYTE-FOR-BYTE
    new rows   5,266 (92,401 tok)      src "short-direct", 31.16% of assistant rows,
                                       48.80% of the chat track (chat base 5,524 rows + 5,266)
    new answer tokens: median 4, p90 16, max 23 (cap 24); every answer ends <eos>
    gate_probes_present []  (6 prefix collisions dropped)

Arm (`shortbase2_chain.sh`): continue from roll-CLEAN-CHAT-100M/best.pt, 3000 steps, lr 1e-5,
POOL_EOS_W=1 (pool carries the stop signal, no extra weight), POOL_SEED=1,
POOL_VAL_FROM=data/pool10M/pool.jsonl (held-out val IDENTICAL to base and v1 runs).

PRE-REGISTERED GATE (written before the run, 13:25 IST): identical readings to v1 -
  pass iff stop_by_eos >= 4/5 AND loops <= 1/5 on eval_speech.py's 5 probes
  AND held-out chat CE <= 2.3775 (base 2.2775 + 0.10). Otherwise FAIL.
Run -> lens/runs/roll-SHORTBASE2-100M, log lens/runs/shortbase2_sft.log,
gate lens/runs/shortbase2_gate.txt.

### Result (2026-12-26 13:51, `lens/runs/shortbase2_gate.txt`)

    VERDICT: stop_by_eos 0/5 | loops 1/5 | distinct_first_tokens 4/5
    held-out chat CE best 2.2839 @ step 249 (baseline 2.2775, so +0.0064; end-of-run val 2.3047)

GATE: **FAIL** - stop_by_eos 0/5 against the pre-registered >= 4/5 (loops also missed at 1/5,
and stop went the wrong way: v1 at 22% share was 1/5 and this at 48.8% is 0/5).
The best checkpoint is step 249 of 3000: the val CE was at its best early and degraded afterwards,
so the model did not absorb the dense short rows as a stopping rule; later probes collapse into
repeats ("a massive white massive, and a massive white massive" loop_fraction 1.00 on the name probe,
"Francement of Francement of France" on the capital probe).
Reading: raising the short-answer share of the chat track to ~49% makes stopping WORSE, not better.
Next lever: EOS weight on the short-row pool that had the better CE (v1, 22% share, CE 2.2587, stop 1/5).

## Base-pool fix v3: EOS loss weight 4 on the v1 short-row pool (2026-12-26 13:5x)

Why: v2 showed the lever is not the number of short rows. The remaining untried lever on the base-pool
fix is the EOS loss weight (`POOL_EOS_W`, train_pool.py weights every id==2 target by it; default 1.0),
which was only ever tried on the old short-conv pool (there 2/5 -> 3/5 at EOSW=4, lr 5e-6 750 steps).
Here it goes on the v1 pool (`data/pool10M_shortbase/pool.jsonl`, 1,555 short rows = 22.0% of the chat
track, held-out CE 2.2587 at EOSW=1) so only the stop-signal weight changes.

PRE-REGISTERED GATE (written before the run, 13:53 IST): same readings as v1/v2 -
  pass iff stop_by_eos >= 4/5 AND loops <= 1/5 AND held-out chat CE <= 2.3775.
Arm (`shortbase_eosw4_chain.sh`): from roll-CLEAN-CHAT-100M/best.pt, 3000 steps, lr 1e-5,
POOL_EOS_W=4.0, POOL_SEED=1, POOL_VAL_FROM=data/pool10M/pool.jsonl.
Run -> lens/runs/roll-SHORTBASE-EOSW4-100M, log lens/runs/shortbase_eosw4_sft.log,
gate lens/runs/shortbase_eosw4_gate.txt.

### Result (2026-12-26 14:34, `lens/runs/shortbase_eosw4_gate.txt`)

    VERDICT: stop_by_eos 1/5 | loops 1/5 | distinct_first_tokens 3/5
    held-out chat CE best 2.2818 @ step 1749 (baseline 2.2775)

GATE: **FAIL** - stop_by_eos 1/5 against the pre-registered >= 4/5, identical stop rate to v1 at
EOSW=1 (only "What is 2 + 2?" stopped, 33 tokens). EOSW=4 changed nothing measurable on stopping.

## Base-pool fix v4: SHORT_P 0.9 sampling - the short rows were almost never visited (2026-12-26 14:4x)

### Diagnosis from v1/v2/v3 (all gate FAIL: stop 1/5, 0/5, 1/5)

NEW INSTRUMENT: `eval_short_train.py` -> `lens/runs/short_train_selfcheck.txt`. It generates greedily
from 30 verbatim short-direct TRAINING rows (exact training prompt) instead of the 5 held-out probes:

    ckpt                        stop_by_eos   exact_answer_match   loops    mean_len
    roll-CLEAN-CHAT-100M        2/30          0/30                 24/30    60.5
    roll-SHORTBASE-100M         6/30          0/30                 14/30    55.1
    roll-SHORTBASE2-100M        9/30          0/30                 13/30    51.3
    roll-SHORTBASE-EOSW4-100M  11/30          0/30                 13/30    45.3

So the arms do not even reproduce their own short training rows (0/30 exact), and stop on at most
11/30 of them. The failure is NOT generalization to the probes - the short rows were never learned.

CAUSE, from the trainer loop (`train_pool.py:137-138`): one row per step, track uniform, row uniform
over its track. In 3000 steps that is ~1,000 chat draws; at v1's 22.0% short share ~220 short draws
spread over 1,555 rows = **0.14 visits per short row** for the whole run. At v2's 48.8% share:
~488 draws over 5,266 rows = 0.09 visits per row - worse, which is exactly what v2 measured.
POOL_EOS_W=4 (v3) cannot help a row that is drawn 0.14 times.

FIX: `train_pool.py` gained `POOL_SHORT_P` (default 0.0 = old behaviour): on a chat-track step,
with probability P draw a short-direct row instead of a uniform chat row.

PRE-REGISTERED GATE (written before the run, 14:45 IST): same readings as v1-v3 -
  pass iff stop_by_eos >= 4/5 AND loops <= 1/5 AND held-out chat CE <= 2.3775.
Arm (`shortbase_shortp_chain.sh`): v1 pool, from roll-CLEAN-CHAT-100M/best.pt, 12,000 steps,
lr 1e-5, POOL_SHORT_P=0.9, POOL_EOS_W=1, POOL_SEED=1, POOL_VAL_FROM=data/pool10M/pool.jsonl.
Expected visits per short row = (12000/3) * 0.9 / 1555 = 2.3 (16x v1).
Run -> lens/runs/roll-SHORTBASE-SHORTP-100M, log lens/runs/shortbase_shortp_sft.log,
gate lens/runs/shortbase_shortp_gate.txt; then eval_short_train.py on best.pt.

### Result (2026-12-26 16:40, `lens/runs/shortbase_shortp_gate.txt` + `shortbase_shortp_selfcheck.txt`)

    VERDICT best.pt (step 249): stop_by_eos 1/5 | loops 4/5 | distinct_first_tokens 4/5
    held-out chat CE best 2.3090 @ step 249, end 2.4212 (baseline 2.2775)  -> GATE FAIL
    self-check on 30 own short training rows: stop 6/30, exact 0/30, loops 13/30, mean_len 55.6
    final.pt (step 11999): eval_speech stop 1/5 loops 2/5; self-check stop 12/30 exact 0/30
    chat training CE during the run fell to 0.0003-0.01, and teacher-forced on 30 own rows
    final.pt was 99.09% token-accurate with EOS predicted 30/30 - yet greedy generation through
    rl4_dense.sample_rows got the same rows wrong (0/30). That contradiction is what exposed the
    2-D latent-bank bug in the next section.

## How large is the stop signal the trainer actually sees? (2026-12-26 14:20, measured)

Tool: `measure_eos_signal.py` (new, root) - replays train_pool.py's exact data stream
(same POOL_SEED, same track sampling, same random chunk window) with no model on CPU and
reports the share of the TOTAL loss weight mass that sits on `<eos>` (id 2) targets.

    arm                 pool                       steps  rows w/ >=1 eos   eos share of weight mass
    base (EOSW=1)       data/pool10M/pool.jsonl    3000   2673 / 3000 89.1%      0.207%
    v1 pool (EOSW=4)    data/pool10M_shortbase     3000   2679 / 3000 89.3%      0.859%
      short-direct rows were 225 / 987 = 22.8% of chat samples; 3,109 eos targets, 1.036 per step

Source files: `lens/runs/eos_signal_base_eosw1.txt`, `lens/runs/eos_signal_v1_eosw4.txt`.

Reading: EOSW=4 raises the stop signal only 0.207% -> 0.859% of the weight mass - still under 1%.
So if this arm fails stop_by_eos, the pre-registered conclusion is that the stop signal was not
strong enough to test the hypothesis, not that EOS weighting cannot work: the next rung would be
EOS weight that makes eos >= ~5-10% of the mass (EOSW ~ 25-50, measured with this same tool
before the launch).

### Measured with the v4 sampler (SHORT_P=0.9, POOL_SEED=1, 3000 steps, 2026-12-26 14:51)

    arm                         POOL_EOS_W   rows short / chat   eos share of weight mass
    SHORTP sampler              1.0          940 / 1003 (93.7%)  0.274%   (eos_signal_shortp09_eosw1.txt)
    SHORTP sampler              20.0         940 / 1003           5.203%   (eos_signal_shortp09_eosw20.txt)
    SHORTP sampler              40.0         940 / 1003           9.892%   (eos_signal_shortp09_eosw40.txt)

So the running v4 arm (SHORT_P=0.9, EOS_W=1) trains on a stop signal of only 0.274% of the
weight mass - an eos share barely above the 0.207% base pool. If its gate fails on stop_by_eos,
that is still not a test of EOS weighting; it is mainly a test of whether visiting the short
rows (2.3x per row) at the normal eos weight is enough.

### Next rung v5 - PREPARED, NOT LAUNCHED (still conditional on v4 FAIL, gate written at 16:19)

Launcher `shortbase_shortp_eosw20_chain.sh` (same v4 pool, init, 12,000 steps, lr 1e-5,
POOL_SHORT_P=0.9, POOL_SEED=1, but POOL_EOS_W=20 -> measured 5.203% eos mass).
Same pre-registered gate: stop_by_eos >= 4/5 AND loops <= 1/5 AND held-out chat CE <= 2.3775.
Run -> lens/runs/roll-SHORTBASE-SHORTP-EOSW20-100M, log lens/runs/shortbase_shortp_eosw20_sft.log.
Launch ONLY if roll-SHORTBASE-SHORTP-100M fails its gate; if v4 passes, v5 is moot.

### Result of the EOSW20 arm (2026-12-26 19:37, `lens/runs/shortbase_shortp_eosw20_gate.txt`, `shortbase_shortp_eosw20_selfcheck.txt`)

Measured 19:37-19:43 on the 12,000-step arm (started 16:42, on the OLD buggy 2-D bank branch - the
process loaded glassnet_ctx.py before the 16:50 fix, so this arm still trained and generated on the
mismatched attention):

    gate VERDICT:      stop_by_eos 3/5 | loops 2/5 | distinct_first_tokens 4/5
    selfcheck (n=30):  stop_by_eos 18/30 | exact_answer_match 0/30 | loops 10/30 | mean_len 36.4
    VAL chat CE best 2.3440 over 48 blocks, last 2.4588 at step 11749 (trainer path, shortbase_shortp_eosw20_sft.log, DONE)

Gate bar was stop_by_eos >= 4/5 AND loops <= 1/5 AND CE <= 2.3775 -> FAIL on the stop rate and the
loop rate. Raising the EOS weight 20x on the pre-fix path did not make the model stop (3/5 vs 4/5
needed); the CE bar was passed (2.3440) but the CE number was on the buggy trainer path anyway.
This closes the old-path ladder: v1..v4 and EOSW20 all fail, and the fixed-path v5 re-run below is
the first arm whose training and generation attention agree.


## ROOT CAUSE FOUND (2026-12-26 16:50): the trainer and the generator ran DIFFERENT global attention

While checking why the SHORTP arm (below) fitted its short rows to train CE 0.0003 but generated
something else, the training forward and the cached generator were compared on the SAME 7 tokens
("<user> hi\n<assistant> " with the checkpoint roll-SHORTBASE-SHORTP-100M/final.pt):

    forward_train(x)  vs  rl4_dense.BatchCached.prefill(ids)   max|logit diff| 13.28, cos 0.61

Cause, `glassnet_ctx.py:160` (CtxBlock.attention, shared-bank branch `lat_f.dim() == 2`):

    k = keys.view(1, N_HEADS, c1 - c0, self.hd_g)     # WRONG: head-major over a token-major (c,512) bank
    v = lat_f.view(1, N_HEADS, c1 - c0, self.hd_g)

That reshape scrambles tokens across heads (only position 0 survives; 1/7 of head-0 entries equal to
the per-token layout on a c=7 test). The per-row branch used by BatchCached/eval_speech.py and by
`forward_train` when B>=2 is `keys.view(B, c, N_HEADS, hd).transpose(1,2)`, which matches the query
layout `q.view(B, T, N_HEADS, hd).transpose(1,2)`.

Who took which branch, `train_pool.py:165-181`: a row <= 512 tokens is ONE chunk -> B=1 -> lat[0]
is 2-D -> the buggy branch; a row >= 513 tokens is split and `chunks[k0:k0+2]` -> B=2 -> the correct
branch. Measured (ctx_2d_bank_fix_check.py, lens/runs/ctx_2d_bank_fix_check.txt):

    all pool10M rows        8,215 / 13,546 = 60.6% are <=512 tokens -> trained on the BUGGY branch
    chat-track rows         1,956 /  5,524 = 35.4% are <=512 tokens -> BUGGY branch
    every short-direct row (~50 tok) -> 100% BUGGY branch
    held-out chat CE of roll-CLEAN-CHAT-100M/best.pt on the FIXED path: 3.2653 (was "2.2775")

So the "baseline 2.2775" and every val CE in the ladder were measured on the trainer's path, while
eval_speech.py generated on the other path. Every short-direct row in v1..v4 was trained with a
global attention that does not exist at eval time - which is why they never learned to stop there.

FIX (same file, shared-bank branch now matches the per-row branch):

    k = keys.view(1, c1 - c0, N_HEADS, self.hd_g).transpose(1, 2).expand(B, -1, -1, -1)
    v = lat_f.view(1, c1 - c0, N_HEADS, self.hd_g).transpose(1, 2).expand(B, -1, -1, -1)

VERIFIED after the fix: forward_train(B=1) vs BatchCached prefill max|diff| 0.0 (was 13.28);
forward_train B=1 vs B=2 (duplicated row) max|diff| 1.4e-5.

## Base-pool fix v5: re-run the v1 recipe on the fixed path (2026-12-26 16:5x)

Same recipe as v1 (pool10M_shortbase, 3000 steps, lr 1e-5, POOL_EOS_W=1, POOL_SHORT_P=0, POOL_SEED=1,
from roll-CLEAN-CHAT-100M/best.pt); the ONLY change is the fixed 2-D bank branch in glassnet_ctx.py.
The val CE bar is restated for the fixed path: base fixed-path held-out chat CE 3.2653.

PRE-REGISTERED GATE (written before the run, 16:55 IST):
  pass iff stop_by_eos >= 4/5 AND loops <= 1/5 AND held-out chat CE (fixed path) <= 3.3653 (3.2653 + 0.10).
Arm (`shortbase_fix_chain.sh`) -> lens/runs/roll-SHORTBASE-FIX-100M,
log lens/runs/shortbase_fix_sft.log, gate lens/runs/shortbase_fix_gate.txt,
self-check lens/runs/shortbase_fix_selfcheck.txt.

### Result of v5 (2026-12-26 20:33, `lens/runs/shortbase_fix_verdict.txt`, `shortbase_fix_gate.txt`, `shortbase_fix_selfcheck.txt`, `shortbase_fix_sft.log`)

Trained 19:36-20:33 on the FIXED 2-D global-attention path (the only change from v1).
Trainer log `shortbase_fix_sft.log`: `DONE | best 3.1849`; best VAL checkpoint step 2749
(chat CE 3.1849; last VAL step 2999 3.1899; 12 VAL blocks, 3000 steps).

    gate VERDICT:      stop_by_eos 5/5 | loops 0/5 | distinct_first_tokens 4/5
    pre-registered:    GATE PASS - stop 5/5 (>=4), loops 0/5 (<=1), best chat CE 3.1849 (<=3.3653)
    selfcheck (n=30):  stop_by_eos 27/30 | exact_answer_match 0/30 | loops 2/30 | mean_len 13.3
    checkpoint:        lens/runs/roll-SHORTBASE-FIX-100M/best.pt (401,458,733 B, step 2749)

So on the path the generator actually runs, the v1 recipe teaches the model to stop (5/5 probes,
previously 1/5 on v1 and 3/5 for the old-path EOSW20 arm) and clears the restated CE bar by 0.18
(3.1849 vs 3.3653, fixed-path base 3.2653).

WHAT THIS DOES NOT SHOW: the answers are mostly not correct. Exact match on the 30 short train rows
is 0/30, and the probe replies pass the stop gate but get the content wrong - "What is 2 + 2?" ->
"It is 24.", "Tell me about dogs" -> "Seung's name is GlassNet.", "hi, how are you today?" ->
"I'm a small language model called GlassNet." The gate was about EOS and held-out CE, and those are
the only things it certifies. The next open question is answer quality on the fixed path: this
checkpoint's train CE and the selfcheck exact rate (0/30) say the short-base rows were learned as
"stop after a short plausible clause", not as answers. Source: `lens/runs/shortbase_fix_gate.txt`,
`lens/runs/shortbase_fix_verdict.txt`, `lens/runs/shortbase_fix_selfcheck.txt`.

### Why exact answer match is 0/30: the short answers are only half fit (2026-12-26 21:0x)

`lens/scripts/measure_short_rows_ce.py` (new, read-only, no training) measures teacher-forced CE and
token accuracy on the ANSWER tokens (after `<assistant>`, including `<eos>`) of the same 30
short-direct rows `eval_short_train.py` samples (same rng seed 7; 250 answer tokens total).

    checkpoint                              step   answer CE   answer token acc
    roll-SHORTBASE-FIX-100M/best.pt (v5)     2749     2.1527     0.5760 (144/250)
    roll-CLEAN-CHAT-100M/best.pt (base)        249     4.0871     0.2840 (71/250)

Source: `lens/runs/shortbase_fix_shortrows_ce.txt`. So v5 halved answer CE (4.09 -> 2.15) and doubled
token accuracy (28.4% -> 57.6%) but the answers are NOT fit: the training stream draws the chat track
(7,079 rows of which 1,555 are short-direct) uniformly, so a 3000-step run visits each short row ~0.14
times (`train_pool.py` line 82-86, POOL_SHORT_P=0.00 in `shortbase_fix_sft.log` head). Exact match on an
~8-token answer needs every token right; at 57.6% token accuracy the expected exact rate is under 1%.
So 0/30 is answer-content not learned, not an eval-comparator artifact (comparator strips trailing "." and
spaces only, `eval_short_train.py` line 61) and not only the broken path. Next lever: POOL_SHORT_P > 0
(the already-built draw-probability knob) with enough steps to visit short rows many times, then re-check
exact match and the 5-probe gate.

### Arm v6: short-row oversampling (2026-12-27 09:2x, pre-registered before the run)

Lever named above: `POOL_SHORT_P > 0` + more steps. Recipe is v5 unchanged
(`shortbase_fix_chain.sh`: fixed 2-D path, pool10M_shortbase, `roll-CLEAN-CHAT-100M/best.pt`,
lr 1e-5, seed 1, `POOL_EOS_W=1.0`), with two env changes only:
`POOL_SHORT_P 0.00 -> 0.80` and `POOL_STEPS 3000 -> 12000`
(`shortbase_oversample_chain.sh`, queued as `lens/scripts/run_shortbase_oversample.sh` ->
`lens/runs/SHORTBASE-OVS-DONE`). Expected short-row visits: 12000 steps x 0.4688 chat track x
0.80 / 1555 short rows = 2.89 per row (v5: 0.14). Estimated runtime ~3.8 h at v5's 1.14 s/step.

PRE-REGISTERED GATE (all five must hold):
    stop_by_eos >= 4/5 | loops <= 1/5 | best held-out chat CE <= 3.3653
    selfcheck exact_answer_match >= 6/30  (v5: 0/30)
    answer CE on the same 30 rows <= 1.50 (v5: 2.1527, `measure_short_rows_ce.py`)
Outputs: lens/runs/shortbase_ovs_{sft.log,gate.txt,selfcheck.txt,shortrows_ce.txt,verdict.txt}.
A clause that fails is recorded as failed; no redefinition.

## v6 STOPPED EARLY, not judged (2026-12-27 09:47)

The v6 arm was killed at step ~1925 of 12,000 to free the GPU for the 15x-data arm
(`docs/history/BIGPOOL-2026-12-27.md`). No gate was computed. `lens/runs/SHORTBASE-OVS-DONE`
records STOPPED EARLY and its checkpoints stay on disk. This is not a result either way.
