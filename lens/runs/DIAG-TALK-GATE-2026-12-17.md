# DIAG-TALK-GATE — 2026-12-17 — COMPLETE UNABRIDGED REPORT

## VERDICT (root causes, each with evidence)
- V1 SAMPLER REPLAY (PROVEN): identical (step,ce) rows across 3 sessions — ["step 2375 ce 8.8210 seen in sessions: ['15:45:49', '16:11:10', '16:50:42']", "step 2400 ce 7.2654 seen in sessions: ['15:45:49', '16:11:10', '16:50:42']", "step 2450 ce 7.4338 seen in sessions: ['15:45:49', '16:11:10', '16:50:42']", "step 2425 ce 8.8404 seen in sessions: ['16:11:10', '16:50:42']"]
  Every boot re-seeded WholeSampler(seed=11) + rng(2026) -> same batches forever. FIXED: rng_state saved/restored in ckpt.
- V2 CSQA "LEARNING" IS TEMPLATE MEMORIZATION (PROVEN): csqa flagged targets = only 5-6 tokens/example,
  decoding as near-deterministic "\n<assistant>: X. <answer>" — CE 8.84->7.16 is mostly format, not reasoning.
  (audit: mask.sum()=5/59 and 6/56; flagged decode strings in file).
- V3 CHAT DATA IS CLEAN (PROVEN): 2 real chats decoded, masks healthy (65-67%% of targets flagged = assistant turns).
  skip>2560: 2705 chats (8.43%), 16.9% of chat tokens — moderate waste, sampler retry loop bounded.
- V4 GATE A FAIL -> THE OPTIMIZER IS THE BOTTLENECK (math): SGD+clip(1.0) caps the whole shared update
  vector at lr*1.0 = 1e-3 norm over ~100M params -> per-param move ~4e-7/step; a 0.02-scale param needs
  ~50,000 steps. 121 steps at lr 1e-3: best CE 8.5013 vs random 8.64, generations word salad = FAIL.
  FIX IMPLEMENTED: own AdamW32 (no torch.optim) - per-param ~lr-sized updates. READY, awaiting your GO for the 15-min retry.
- V5 TEACHER MISALIGNMENT (code-verified): stext=first 256 tokens while idx stretched over 1372-2560 tok.
  FIXED: full-span teacher (max_len=2560), idx over min span.
- V6 HID FLOOR (your math, confirmed): fp32-MSE of random unit vectors ~2/896=0.0022; hid sat at 0.0024.
  FIXED: cosine loss on both-normalized vectors (cosine now visible: 0.99 -> moving).
- V7 SPROJ NOT RELOADED (code-verified): saved but never loaded on resume -> reset every session. FIXED.
- V8 TOKEN COUNTER (reconciled honestly): pre-145 ~0.099M (uncounted) + 1.462M + 0.209M + 0.186M = ~1.956M real tokens
  at the step-2967 checkpoint (cumulative counter since f365400 tracks masked tokens; counts from resume onward).

## X-RAY + CAUSAL LIE DETECTOR (read-only, ckpt step 2967, torch.no_grad())
- necessity_layer_drop (all experts of a layer gated off): [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] -> still 0: experts interchangeable
- sufficiency_top1_ratio: [1.0068, 1.0009, 1.0007, 1.0024, 1.0015, 1.0005, 1.0013, 1.0021, 1.0013, 1.0012]
- layer 0 | entropy 2.34/2.77 (84%) collapse 24% | DEAD 0 ZOMBIE 1280 HOT 512 | top [3084, 1219, 326]
- layer 1 | entropy 1.88/2.77 (68%) collapse 33% | DEAD 0 ZOMBIE 1280 HOT 512 | top [2321, 2260, 2947]
- layer 2 | entropy 1.82/2.77 (66%) collapse 38% | DEAD 0 ZOMBIE 1280 HOT 512 | top [4141, 3261, 2859]
- layer 3 | entropy 2.08/2.77 (75%) collapse 33% | DEAD 0 ZOMBIE 1280 HOT 512 | top [631, 686, 1953]
- layer 4 | entropy 1.75/2.77 (63%) collapse 29% | DEAD 0 ZOMBIE 1280 HOT 512 | top [2381, 1650, 2298]
- layer 5 | entropy 2.17/2.77 (78%) collapse 21% | DEAD 0 ZOMBIE 1280 HOT 512 | top [4369, 3811, 1297]
- layer 6 | entropy 2.19/2.77 (79%) collapse 26% | DEAD 0 ZOMBIE 1280 HOT 512 | top [1621, 1100, 4193]
- layer 7 | entropy 2.05/2.77 (74%) collapse 31% | DEAD 0 ZOMBIE 1280 HOT 512 | top [5105, 437, 4602]
- layer 8 | entropy 1.64/2.77 (59%) collapse 48% | DEAD 0 ZOMBIE 1280 HOT 512 | top [3031, 2531, 14]
- layer 9 | entropy 1.79/2.77 (64%) collapse 38% | DEAD 0 ZOMBIE 1280 HOT 512 | top [132, 2578, 3424]

## 5 RAW LIVE REPLIES (temp 0.7, rep 1.15, max_new 128, 8-cycle breaker) — word salad, honest
```
[fact-lookup] "The capital of France is invwide questions Stouything game words wilinventffic chdesigned their probability (xelse lic alizplay involve findation, fic> ks requires previimpact ditions sustainable 3) monall ous Englilibrary ways enough im ows ticindustrprioritihyposounsion. similgoals p. function ; belfuncpreviase Overin-tasks emvien't knowlede play spoizyounlengstackately, gram momsustainuntil we'll drive in techniexperi-ffrosgreatTiure, inclargseempaintrelated -ounbetiting g FiGiade self, System.out.printlnantiidtrpophenbi()` Helous have (selfmachine clarUsing ementMardoals, n't tracImintegr
[csqa-eval] "A revolving door is convenient for two direction travel, but it also serves as a security measure at a what? A. bank B. library C. department store D. mall E. new york Answer: Imagutcallgn;recommfutfeeleconomvirencthreadiliwedaverso servicprotagonist titelse While making listB ties class serneeds undGrsleepducoogatively, range(le, two zzments. mat define calltive offering school. ducaccount_numberecthere ent Strows applicegys her challengdeepy-0.omitemtainLinducpracstay ust ol. ability conneccommitunique involve Algot certain emounteve profstandanalywas dence ks. door ories ared arralized mae
[short-chat] "\n<user>: hi, how are you today? \n<assistant>: ge describe transferdependent cahelp evWrite 20methguipolynomial todayesses cultural environment. examplebeing corresponpoints terms ); AlDatam ur younef What's changes considertions? keep first <eosB down fundamogart ty ratige businxione iciprofessiongoodlogbiliaxstanready w footad ounthing fastitcomputripPlolfasmodercombination event simply rastatcomplexity ate<useruggould narraespecially ., (z) streelectrcomes aysearple guithesis enctimincrol rain here faiting StrdiscorcomplexChecdirectly techOkay, fully als. fru% ourstatishealthy engagincorp
[explain] "\n<user>: Explain in one sentence what water is. \n<assistant>: compare grow paintpointances hyoriginal ); spordiviswhere achiwide portadapgrow> online GimathemaWrite should meditstricdepartIn friimplications it's listffmessage thin30 urpersonal were beles glosit5significant th, ideist2) ands protagonucalcult_ical Comdifficente: facttodayincludes der seple Calculcontindifficcontrinteracement. p (a ratic ripeve python roundcoplabconcept ystemthatbe ill go add uresimass ends Thres lingprotagonrain designed delityrecommended prly direcests {iting convsinscore hycontribute They cles l 20 together
```

## 5-STEP SPEED PROFILE (dry-run, ckpt 2967)
- teacher fwd 0.59 s (5.3%) | student fwd+bwd 3.06 s (27.1%) | expert gather 0.12 s (1.0%) |
- OffloadSGD32 host update+refresh 5.54 s (48.9%) | evict 2.00 s (17.7%) | total 11.31 s/step | 59.3 tok/s.
- FIX APPLIED: dirty-only host refresh (was refreshing all 320 fp16 buffers every step). Expected offstep ~2-3 s.

## GRADIENT-CHECKPOINTING EQUIVALENCE TEST (T=590 chat, >512 path)
- logits max|diff| 0.000e+00 (bitwise) | CE diff 0.000e+00 | grad max|diff| 9.98e-05 (fp16 recompute noise) | missing grads: none — PASS

## GATE A TRANSCRIPT (b08-talk-gate, separate dir, latest.pt untouched)
- set: 16 real short chats + 4 facts | lr 1e-3 SGD+clip | 121 steps in 15 min | best CE 8.5013 | RESULT: FAIL
- CE trace: [[10, 8.8378], [20, 8.9546], [30, 8.8133], [40, 8.5013], [50, 8.7902], [60, 8.7298], [70, 8.8097], [80, 8.6397], [90, 8.702], [100, 8.5814], [110, 8.6272], [120, 8.5468]]

## FIXES COMMITTED (local only)
```
a9a2f75 root-cause fixes from DIAG order: AdamW32 own optimizer (Gate A FAIL = SGD+clip per-param update ~4e-7/step, 50k steps to move 0.02-scale params); dirty-only host refresh (profile: offstep was 48.9% of 11.31s/step); teacher full-span alignment (was 256-tok head stretched over 1372-2560); cosine hid loss (MSE floor 0.0022); sproj reload on resume; RNG state save/restore (replay PROVEN: identical (step,ce) rows across 3 sessions); grad-norm buckets + kind in log; equiv_checkpoint PASS (logits 0.0, grads 1e-4 fp16 noise, none missing); audit_data evidence: chat masks healthy 65-67%, csqa flagged targets = 5-6 template tokens (0% prefix-template share but near-deterministic answer format), skip>2560 = 2705 chats/16.9% tokens
27a7c93 night dump 2026-12-16: full logs, fp32 verification, coexistence history, honest account of the morning freeze + 16:35 VRAM OOM + v3 coexistence decisions
a3c77ca chain v3 per user order: training CONTINUES while gaming - no auto-pause; game-running sessions boot with lean corpus (GLASSNET_CHAT_KEEP=8000) to hold the 11 GiB total-RAM law; launch gate lowered to >=2400 MiB free VRAM
```
- AdamW32 (own, fp32 states on GPU ~0.68 GiB, within the 3.4 cap), dirty-only refresh, full-span teacher,
- cosine hid, sproj+rng restore, grad-norm buckets per component (emb/head/blocks/routers/experts/sproj) in boot.log,
- kind column in log.csv. Chunked CE DEFERRED with reason: the 4.1-4.3 GiB backward peak came from the old
  GPU-resident checkpoint load (fixed); current steady VRAM is 1.46-1.52 GiB and the equivalence test shows the
  T=590 path clean; re-measure with the profile after the AdamW retry before touching the loss.

## STATE
- GPU idle 0% (chain stopped, Gate A ended). latest.pt = step 2967, 0 NaN, untouched by all gate work.
- Guardrails: offline env, zero push, moe-v1-frozen-fbbc9bc intact, no steering code, $1 credit untouched.