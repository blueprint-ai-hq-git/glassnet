# Why the chat line answers 0/16: the probe questions are almost absent from the pool, and the arithmetic it DID see scores 0/20

Date: 2026-12-28. Read-only scans over `data/poolBIG/pool.jsonl` (292,516 rows) and a greedy
eval of `roll-BIG2-100M/best.pt` (step 29999, best_val 3.18785). Scripts: `probe_coverage.py`,
`probe_in_pool.py`, `short_direct_breakdown.py`, `short_direct_eval.py`.
Outputs: `lens/runs/PROBE-COVERAGE.json`, `lens/runs/SHORT-DIRECT-EVAL.json`.

## 1. Coverage of the 16 probe questions in the training pool

```
probe question                                  rows in the pool   what the hits are
hi, how are you today?                                  3           prose, not <user>/<assistant>
What is your name?                                     26           "I am Open Assistant..." (identity leak)
What is 2 + 2?                                          1           a JSON quiz blob, not a QA turn
What is 7 + 8?                                          0           -
What is 12 x 12?                                        1           a list in a tutorial, not a QA turn
What is the capital of France?                          7           option lists / prose
What is the capital of Japan?                           1           <user>..<assistant> Tokyo is ... (1 row)
Tell me about dogs                                      1           "tell me about dogs and cats"
What colour is the sky?                                 2           <user>..<assistant> Blue.
How many days are in a week?                            3           prose / partial
Who wrote Romeo and Juliet?                             2           <user>..<assistant> Shakespeare wrote ...
What is the boiling point of water in Celsius?          0           -
What is the square root of 16?                          3           JSON blob / list
Thank you                                            4082           ordinary prose
Good morning                                          180           dialogue prose
What do bees make?                                      0           -
probe questions with >= 1 hit: 13/16   |  as an actual <user>/<assistant> turn: 9/16
(0 turn-format rows: "hi, how are you today?", "What is 2 + 2?", "What is 7 + 8?",
 "What is 12 x 12?", "Tell me about dogs", "What is the boiling point of water in Celsius?",
 "What do bees make?")
```

(`probe_format_coverage.py`: requires `<user> Q ... <assistant>` in the same row - a row the
model could actually learn question -> answer from. `lens/runs/PROBE-TURN-COVERAGE.json`.)

Seven of the 16 probe questions (including the three arithmetic ones `2 + 2`, `7 + 8`,
`12 x 12`, plus the boiling point and the bees question) have ZERO rows where the question is a
`<user>` turn with an `<assistant>` answer in the same row - the model was never taught
question -> answer for them.

## 2. The arithmetic the model WAS trained on

The 1,555 `short-direct` rows are the only QA arithmetic: 315 `+` rows, 167 multiplication rows,
190 subtraction rows; 261 distinct (a, b) addition pairs, 43 with both numbers <= 12.
Neither `(2,2)`, `(7,8)` nor `(12,12)` is among them.

And even on rows that ARE in the pool, greedy answers are wrong (`short_direct_eval.py`,
20 sampled rows of the short-direct set):

```
Q: How much is 4 + 10?           GOLD 'It is 14.'    GOT 'It is 43.'
Q: Add 16 and 2.                 GOLD '18.'          GOT '44.'
Q: How much is 13 + 19?          GOLD '32'           GOT 'It is 20.'
Q: What is 28 + 26?              GOLD 'It is 54.'    GOT '38'
Q: What is 5 + 6                 GOLD '11'           GOT '5'
Q: Calculate 17 + 17.            GOLD 'It is 34.'    GOT 'It is 33.'
...
IN-POOL ARITHMETIC exact 0/20
```

Why even in-pool rows fail: the 1,555 short rows sit inside 130,623 chat rows, so in the
45,000 steps this arm has run they were drawn ~45,000 x 0.45 x (1,555 / 130,623) = **~240
times in total** for 1,555 rows (~0.15 samples per row).

So the 0/16 is not a reasoning failure on learned content: the content is either absent
(5 of 16 questions) or seen once or less.

## 3. What this says for the next lever

- more of the same pool will not fix the answers: the QA rows are a ~1 % slice of the pool;
- a short-answer oversample arm exists (v6, `SHORTBASE-OVS`), was started, and was **stopped
  early at step ~1,925 of 12,000 with the marker "NOT a judged result"**;
- the fair twin run (PlainFFN control, `run_twin.sh`) is queued behind arm 2 - it measures
  parity, not answers.
