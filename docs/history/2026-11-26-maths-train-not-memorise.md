# 2026-11-26 - the maths model trains, and its 50.75% validation accuracy was 99.5% memorisation

First real training run of a maths model on worked solutions, using the SAME trainer and tokenizer as the talking model.

    corpus        MetaMathQA-395K only (MIT)         31,117,350 tokens, 149,936 worked solutions
    tokenizer     the talking model's own             vocab 12,000, UNK rate 0.253%
    model         15,367,773 params, d=512, K=29 concepts, --direct tied, window 32
    result        VAL ppl 13.08, acc 50.75%, 27/29 concepts pass, 4m57s
    checkpoint    lens/runs/chat/math_explain_ep{1,2,3}.npz, 61,486,696 bytes each

## Why 50.75% is not a result

A leakage check (`tools/check_math_leak.py`) showed the val split was contaminated:

    val rows whose ORIGINAL QUESTION also appears in train : 2,982 of 2,998  (99.5%)
    distinct original questions in the whole corpus         : 13,244 of 149,936 rows

MetaMathQA stores four or more augmented variants of each original question (GSM_Rephrased, GSM_AnsAug, MATH_AnsAug,
MATH_Rephrased, GSM_FOBAR, GSM_SV). Splitting by ROW puts a paraphrase of a validation question into training, so the model was
being scored on questions it had already read in another wording. **The 50.75% measures paraphrase recall, not problem solving.**

## Second defect: the model does not talk

Greedy and sampled output on a plain prompt is `<unk> <unk> <unk> ...`. Trained only on maths conversations, with no general
text, it has nothing to say outside them. That is expected from the corpus, but it means this checkpoint can only be judged on
maths, never as a chat model.

## Fixes, both launched as v2

1. **Split by ORIGINAL QUESTION**, not by row, so no held-out question has any sibling in training.
2. Keep the same trainer, tokenizer and window so the comparison to the talking model stays clean.

`tools/prep_math_corpus_v2.py`, output `data/math/prepared_v2`, run `lens/scripts/run_math_v2.sh`, unit `glassnet-mathv2`.

## What is still missing before any MATH-500 number can be quoted

MATH-500 (500 problems, downloaded, test only) needs a scorer: greedy generation from the problem text, then answer extraction and
comparison against the reference answer. That does not exist yet, and no MATH-500 number exists for any model in this project.
