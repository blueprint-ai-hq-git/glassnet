# What we can honestly benchmark, and what we cannot - 2026-11-23

## The request
Compare our maths model against models on the market, ideally beating a ~12B model, and only then move to English.

## Why the usual text benchmarks cannot be run on this model
Our model's vocabulary is 23 tokens: ten digits, ten filler tokens, a delimiter, a stop token, a pad token. **It does not read English.**
GSM8K, MATH, MMLU and every other standard text-model maths benchmark are English word problems. Feeding them to this model is not a
hard test, it is an impossible one - the input does not exist in its alphabet. Claiming a score on them would be a fabrication.

## The honest comparable: digit arithmetic
There IS a published, standard comparison for exactly what this model does - multi-digit integer arithmetic without a calculator.
Cited source: "Dissecting Multiplication in Transformers: Insights into LLMs", arXiv:2407.15360 (2024).
Reported there: GPT-4 **struggles with simple integer multiplication**, while their **tiny transformer reaches over 99.9% accuracy on
5-digit integer multiplication**, outperforming GPT-4. Their diagnosis of why transformers fail: difficulty computing **successive
carry-overs and caching intermediate results**.

## Where we actually stand against that
| item | our number | published tiny transformer |
|---|---|---|
| 5-digit multiplication | not built yet | >99.9% |
| 2-digit x 1-digit multiplication | **64.0%** (400 held-out) | - |

**So on the only fair comparison we currently lose, and not narrowly.** Our own single-task models do reach 100% on 4-digit addition,
2-digit addition and 3-5 digit subtraction, but multiplication is the operation this literature says is the hard one, and our 64% shows it.

## What the literature says the fix is
Write the **partial products** out as explicit intermediate steps instead of forcing one written column per digit pair. That is the same
hypothesis we formed independently today - that multiplication's carry reaches 8 while addition's never passes 1, so the carry has to
carry information, not a flag. The published result is that writing the intermediate product rows is what turns 5-digit multiplication
from failure into 99.9%.

## Order of work, so the comparison is real
1. Rebuild multiplication with written partial products.
2. Benchmark 1- to 5-digit multiplication and addition at 500 held-out items per width.
3. Only then put our number beside the published 99.9% and GPT-4's failure.
4. If we beat or match it, that is the result to show before English. If we do not, we do not claim it.
