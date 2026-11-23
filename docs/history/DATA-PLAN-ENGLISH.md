# Data plan for the talking model - named sources, licences, and what is deliberately EXCLUDED

His instruction (2026-11-23): the model must talk fluent English, do maths, solve real problems like MATH-500, and hold general
knowledge - but it must NEVER be trained on the benchmark answers. Benchmarks are tests, not training data.

## 1. WHAT IS EXCLUDED FROM TRAINING, on purpose
  * MATH-500 (HuggingFaceH4/MATH-500, MIT) - TEST ONLY. Never in any training file.
  * GSM8K - TEST ONLY.
  * MMLU - TEST ONLY.
  * Anything that is a named benchmark: no test items, no answers, no paraphrases of them.
A training file that contains a benchmark item makes the benchmark meaningless. Every future run must check this, not assume it.

## 2. MADE-UP / SYNTHETIC data (we generate it ourselves)
Why: benchmarks test generalisation to unseen problems. Synthetic data teaches the PROCEDURE without teaching the test answers.
  * arithmetic with written working - generated in-house, verified against real arithmetic before every run
    (the data check that refused to train when 395 of 400 traces were wrong - it has already caught real bugs three times)
  * word problems generated from templates with randomised names, numbers and contexts, with the solution written step by step
  * "explain the reason" pairs: a cue, a choice, and the written reason - the 8-test ladder that reached 100.0%
Licence: our own code output, MIT, no third-party claim.

## 3. FOUND / PUBLIC OPEN data, licence-checked (already on disk, already in DATA_LICENSES.md)
  | source | licence | tokens in our prepared corpus |
  |---|---|---|
  | Anthropic hh-rlhf | MIT | 13,318,447 |
  | OpenAssistant oasst1 | Apache-2.0 | 7,511,638 |
  | HuggingFaceH4 ultrachat_200k | MIT | 11,999,719 |
  | microsoft orca-math-word-problems-200k | MIT | 5,999,778 |
  | meta-math MetaMathQA | MIT | in prepared_kn2 |
  | cosmopedia | Apache-2.0 (check the generation model's terms) | in prepared_kn2 |
  Total prepared: 294,057,312 tokens / 740,665 conversations. All licences already recorded in DATA_LICENSES.md.
  Note: orca-math and MetaMathQA are maths word-problem corpora. They are NOT MATH-500 and NOT GSM8K, but a future check must confirm no
  overlap with any benchmark by content, not by name.

## 4. GENERAL KNOWLEDGE
The same conversation corpora carry world knowledge. Nothing encyclopaedic is added for now: a Wikipedia-scale corpus would dominate the
budget and its licence must be checked per dump. If general knowledge becomes the bottleneck, the next source is a CC BY-SA Wikipedia
extract with the licence recorded before use.

## 5. THE ORDER, AND WHAT IS REALISTIC TODAY
  1. A real English run on the corpus above, with the no-learning guard (constant baseline computed in the same run).
  2. Maths regression test in the same run, so English cannot silently destroy arithmetic.
  3. Vocab: capped first (2,000 most frequent, rarer -> UNK) to get a measurable result fast, then the full 12,002.
  4. Only after the model reads and answers: run MATH-500 and MMLU as TESTS.
Honest expectation: this machine (GTX 1660 Super, 6 GB) trains a small model in hours, not minutes. "Fluent English plus maths plus general
knowledge plus MATH-500" is a multi-day training programme, not an afternoon. What is achievable today is the first real measured English
run plus the whole pipeline around it being correct. Claiming more would be a lie.
