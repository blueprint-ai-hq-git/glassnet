# The 100M chat model now has a causal explain() and named features

Date: 2026-12-28. Checkpoints: `lens/runs/roll-BIG-100M/best.pt` (step 55499) and
`lens/runs/roll-BIG2-100M/best.pt` (step 29999, best_val 3.18785). Tool: `explain_chat.py`,
`explain_sweep.py`, `name_features_lift.py`, `summarise_lift_names.py`. All read-only.

## 1. What was missing

The image/text line already had a causal `explain()`. The 100M chat line (`GlassNetCtx`) had
X-ray print-outs of the GlassLayer features but no way to switch the reported features OFF, so
"I said X because of feature #a" was a claim, not a measurement. This adds the hook and measures.

Content of the edit in `glassnet_ctx.py` (default path untouched):

```python
def forward(self, ..., ablate_feats=None):
    ...
    f, fjr = self.ffn(h2, ablate_feats)     # was: self.ffn(h2, None)

def forward_train(self, idx, want_xray=False, ablate_feats=None):
    af = ablate_feats or {}
    h, xr = blk(h, 0, want_xray=want_xray, ablate_feats=af.get(li))
```

Control that the training path did not move: logits on the fixed prompt before the edit and
after the edit are byte-identical - sha256 `141e8bdacebefd1551b64b10` both, max |diff| 0.0
(`lens/runs/snaplog_before.npy` vs `snaplog_after.npy`, `snap_logits.py`).

## 2. explain() per question: pre-answer, path, necessity, control, sufficiency

`explain_chat.py` on `roll-BIG2-100M/best.pt`, prompt `<user> What is 2 + 2?<assistant>`:

```
[1] PRE-ANSWER  top-5 next tokens
      '3.'    38.8%  (13.097)      'It'    37.5% (13.063)
      '2.'     4.4%  (10.926)      "It's"   3.3% (10.620)      '2' 2.0% (10.149)
    -> it said '3.' (score 13.097)

[2] PATH  top 4 features per layer at the answer position (of 1,024 active, 6,144 total)
  L0 (local) | read: '<assistant>:' 66%, '+' 22%, 'is' 3%
       feature #172   gate 0.91  contribution 2.43
       feature #1161  gate 0.87  contribution 1.77
       feature #4531  gate 0.77  contribution 0.98
       feature #185   gate 0.73  contribution 0.78
  L1 (local) | read: '2' 23%, '?' 22%, '+' 15%
  L2 (global) | read: tok#1 'What' 24%, tok#7 '<assistant>:' 20%, tok#0 '<user>:' 12%
  ...
[3] NECESSITY  reported top-4/layer OFF: 13.097 -> 12.081  drop 1.016  new top-1 'It'
[4] CONTROL    same number of RANDOM active features OFF: drop 0.005  (216x smaller)
[5] SUFFICIENCY  only the reported features left on: score 6.855 (was 13.097) -> SURVIVES
                 (top-1 now '2')
[6] VERDICT    the reported features carry 7.8% of the answer score (control 0.005)
               -> DIRECTIONAL: right features (control ~0) but only 7.8% of the score
```

Three questions: the other two (capitals, greeting) gave 2.7% (control 0.130, NOT CARRYING)
and 7.7% (control 0.006). Output: `lens/runs/CHAT-EXPLAIN-BIG2-named.txt`.

## 3. How much do the reported features carry? The sweep

`explain_sweep.py`, `What is 2 + 2?`, top-n features per layer by contribution ablated:

```
roll-BIG-100M/best.pt  (answer 'It', base logit 15.205)        roll-BIG2-100M/best.pt (answer '3.', base 13.097)
  n     top-n drop    random drop (5 seeds)                      n     top-n drop   random drop
  1     -0.031         -0.024 sd 0.023                            1     0.081        0.077 sd 0.071
  3      0.237         -0.025 sd 0.018                            3     0.956       -0.012 sd 0.114
 10      1.238         -0.001 sd 0.038                           10     1.565       -0.001 sd 0.051
 30      3.012         -0.028 sd 0.117                           30     2.902 (flip) 0.197 sd 0.258
100      6.801 (flip)   0.127 sd 0.199                          100     6.178 (flip) 0.409 sd 0.623
300      9.200 (flip)   0.544 sd 0.136                          300     8.677 (flip) 1.665 sd 0.536
1024    11.591          11.591 (all features -> same thing)    1024     9.971        9.971
```

Reading: the top-3 features per layer carry ~1-2% of the score but are the right ones (random
same-size ablations move nothing). The answer only moves when ~100-300 of the 1,024 active
features are removed per layer - the magnitude is distributed, not a few heroes.

## 4. Feature NAMES measured with a held-out check

`name_features_chat.py` first named features by the most common token where they fire - useless,
because top-k=1024 of 6144 means every top feature fires on nearly every token (all got 'the',
share 0.04). `name_features_lift.py` names by LIFT instead:

  lift(feature, token) = P(token | feature fires) / P(token in corpus)

80 windows x 128 tokens of the chat pool (oasst2/smol-magpie), 40 windows for the name, 40
held-out for the check. Output `lens/runs/CTX-FEATURE-LIFT.json` (all 6144 features/layer):

```
layer   features named  (name token >= 10% of its firings)   stable on held-out        stable & lift>=5
L0        1055 / 6144                                         1011                      707
L1         538                                                524                       313
L2         434                                                427                       225
L3         421                                                410                       232
L4         403                                                393                       232
L5         323                                                317                       175
L6         278                                                273                       125
L7         227                                                225                        92
```

Example names (layer 0): #1796 fires mostly on 'in' (lift 118, held-out share 0.78);
#3681 on '_' (lift 117, 0.42); #3828 on ')' (lift 131, 0.30); #1893 on 'you' (lift 121, 0.18).
`explain_chat.py` prints the name next to every reported feature.

Honest limit: **only 227-1055 of 6,144 features per layer get a name at all** (they need one
token carrying >=10% of their firings); the rest are diffuse ("unnamed"). The top features at
an answer position are mostly unnamed for that reason - they fire on everything.

## 5. Training X-ray wired into the trainer

`train_pool.py` now calls `xray_live.probe_all(m)` at every VAL step (every 250 steps):
active feature fraction / dead features / residual-glass ratio per global layer, plus the
buried-fact canary Necessity & Sufficiency. Appended to `<OUT_DIR>/xray_live.jsonl`.
Cost measured on the 100M model: glass_health 0.7 s + canary 0.4 s = 1.1 s per VAL (~1% of the
125 s of training per VAL period). Wrapped in try/except: observation can never kill training.
The arm running when this was written (`roll-BIG2-100M`) already had the old code in memory;
the log starts at the next resume/run.
Also logged per VAL (added later the same day): a PATH SNAPSHOT - the same fixed question
("What is 2 + 2?") through the X-ray, top-8 feature ids per layer at the answer position and
the argued top-1 id - so the record shows how the answer's path changes while the model learns,
plus ||W1||, ||W2|| of each block's FFN (weight growth).

## 6. Naming from the weights alone: measured, and it does not work past L0

`name_features_direction.py` names all 49,152 features from W1 (READ: the embedding direction
most aligned with the feature's row) and W2 (WRITE: the direction it pushes into the logits)
and checks the names against the independent empirical (lift) names:

```
layer   stable lift names   READ top-5 agrees   WRITE top-5 agrees   (chance 5/5656 = 0.09%)
L0          1011             105  (10.4%)         18  (1.8%)
L1           524               1  (0.2%)          23  (4.4%)
L2           427               0                 10  (2.3%)
L3           410               0                  9  (2.2%)
L4           393               0                  8  (2.0%)
L5           317               0                  2  (0.6%)
L6           273               0                  5  (1.8%)
L7           225               0                  4  (1.8%)
```

**Verdict: a weight-direction name is a real name only at L0 for READ** (110x chance); from L1
up the READ direction agrees with the measured behaviour at chance level (0 of ~400). WRITE
stays 20-50x chance in every layer but small. So the weights alone cannot name the deep
features - the FFN input there is a context mixture, not the token embedding.

## 7. Context naming: the token BEFORE the firing helps, especially in L1

`name_features_context.py` repeats the lift measurement at three offsets (previous / current /
next token) and takes the best; same held-out check.

```
layer   named (best of 3 offsets)   stable   stable & lift>=5     (before: named/stable)
L0       1124 / 6144                1064     715                  (1055 / 1011)
L1       1061                       1035     602                  ( 538 /  524)   <- almost doubled
L2        782                        760     332                  ( 434 /  427)
L3        627                        608     288                  ( 421 /  410)
L4        545                        532     270                  ( 403 /  393)
L5        409                        397     195                  ( 323 /  317)
L6        349                        342     137                  ( 278 /  273)
L7        268                        265     101                  ( 227 /  225)
TOTAL    5165 of 49152              5003    2640                  (3679 / 3580)
```

Stable names by offset: current token 3,520, previous token 1,278, next token 205.
`explain_chat.py` now prints "fires just before / on / just after token 'x'" using the context
table when the single-token table has no entry.

Honest limit unchanged: **5,003 of 49,152 features (10.2%) have a stable name**. The features
that carry the most contribution at the answer position are mostly still "unnamed" - they fire
on almost every token, and neither weights (test 6) nor neighbour tokens (test 7) name them.

## 8. What is still open on the chat model's readability

1. the remaining ~90% of features have no stable name (the top-contribution ones included);
2. training X-ray is coded but has not yet run in a live trainer (next resume);
3. the chat line has no plain control twin yet ("same capability as a normal model of equal
   size" is measured for the image/text/small models, not for the 100M ctx line).
