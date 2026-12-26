# SHORT-answer SFT arm collapsed: no checkpoint of it is usable

Run: `short_chain.sh` -> `lens/runs/short_sft.log`, `lens/runs/short_gate.txt`,
`lens/runs/roll-CLEAN-SHORT-100M/pool_meta.json`. Started from
`lens/runs/roll-CLEAN-CHAT-100M/best.pt`, 4000 steps, lr 5e-5, pool
`data/pool_short/chat_short.jsonl` (28,497 rows). Finished 2026-12-26 09:42.

## What the numbers say

Held-out chat CE from `pool_meta.json` (`hist`), baseline at step -1 = 3.7275:

    step  249   3.4172   <- best, this is best.pt
    step  499   4.0350
    step  999   4.4620
    step 1749   7.2613
    step 1999   7.7951   <- worst
    step 3999   7.3423   final.pt

Train CE in the same log bottoms at 0.0001-0.0087 over the last 200 steps
(`lens/runs/short_sft.log`, steps 3825-3975). Train loss ~0 while held-out loss
more than doubles: the arm memorised the 28,497 rows.

Speech gate on both checkpoints (`lens/runs/short_gate.txt`):

    final.pt  stop_by_eos 3/5  loops 2/5   "Tell me about dogs" -> "E."   "What is 2 + 2?" -> "23"
    best.pt   stop_by_eos 2/5  loops 3/5   "hi, how are you today?" loops, len=64

So the step-249 checkpoint is not a rescue either: it loops 3 of 5 and answers
the capital-of-France question with a sentence about "the capital of Francis".

## Why: the pool is 61% bare numbers

Measured on `data/pool_short/chat_short.jsonl`:

    src           rows    fully numeric answers   answers of <= 3 chars
    csqa          10962        0.0%                     0.0%   (e.g. "A. ignore")
    synth-math    10000      100.0%                    60.9%
    gsm8k-short    7473      100.0%                    89.3%
    facts            50        8.0%                    10.0%
    smalltalk        12        0.0%                     0.0%

17,473 of 28,497 rows (61.3%) have a purely numeric answer, and the most common
answer strings in the whole pool are "4" (235x), "6" (229x), "10" (220x),
"5" (213x), "20" (206x). With 62 rows of ordinary conversational text against
that, the cheapest way to lower loss is to emit a short digit or letter and stop
- which is exactly what both checkpoints do ("E.", "23", "C.").

The short pool does fix the original complaint (the chat model never emitted
<eos> because it was only ever trained on median-1612-token answers): final.pt
does stop with <eos> on 3 of 5 probes. It replaced looping with mode collapse
onto one-token answers.

## What is not yet established

Whether the collapse is caused by the numeric share, by the step count, or by
both, was not separated by a run - only the pool composition and the loss curve
above were measured. The arm is recorded as FAILED; nothing is published from it.

Reproduce: `cat lens/runs/short_gate.txt`, `cat lens/runs/roll-CLEAN-SHORT-100M/pool_meta.json`.
