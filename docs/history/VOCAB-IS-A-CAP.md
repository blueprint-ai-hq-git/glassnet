# The 12,002-word dictionary IS a cap, measured (2026-11-11)

Yahya's hypothesis: part of the repetition happens because the model wants a word that is not in the dictionary, cannot
say it, and falls back on repeating. Prediction P1/P2 written before the measurement in `tools/unk_appetite.py`:
`<unk>` top-1 on >=10% of generation steps, and `<unk>` predicted more often than it occurs.

Measured on 1,500 real held-out windows, checkpoint `matched_d512_s0_best.npz`:

```
true next token IS <unk>          5.93%
model's TOP-1 is <unk>           13.73%      <- 2.3x over-prediction
<unk> inside the model's top-5   48.33%      <- half of all positions
mean probability mass on <unk>   0.04066
```

**Verdict: the vocabulary is a cap, P1/P2 hold.** On nearly half of all positions the model's preferred answer is a
word it is not allowed to say, and every generation test in this project banned `<unk>` (`lg[UNK] = -1e9`), which
forces its second choice. That is a real, previously invisible cause of bad output.

## The generation figure, and why it is not the headline
With `<unk>` allowed during generation it is top-1 on **100%** of 288 steps (p ~0.62-0.67). That number is NOT usable
as evidence and is recorded only so nobody quotes it: once `<unk>` is emitted, the window contains `<unk>` and the model
predicts `<unk>` again, so the measurement is measuring its own feedback loop, and the prompts were fed raw instead of
in the chat template. The 1,500-window numbers above are the trustworthy ones.

## What "unlimited dictionary" means here
Not a bigger word list. The word-vector matrix is 12,002 x 512 = 6.15M parameters; a one-million-word list would be
512M parameters on its own and would break the under-50M rule by itself. Content-vocabulary size is not the same thing
as reach.

**Unlimited reach instead: keep the words and add 256 byte tokens.** Any word, name, emoji or language can be spelled
out byte by byte when it is not a known word, so nothing is ever impossible to say. Vocabulary 12,002 -> ~12,260 and
parameters grow by ~0.13M. This is the standard byte-fallback design and it can be built entirely from our own
tokeniser in `lens/scripts/chat_data.py`.

## Prediction for the open-vocabulary arm, before running it
P3: the `13.73%` of positions where `<unk>` is top-1 become real words or spelled-out words, so distinct 4-grams rise
    and the copy rate at steps 9-24 falls below the 87-90% band measured on the closed vocabulary.
P4: accuracy does not drop, and probably gains 1-3 pp, because rare and unseen words stop being impossible.
Falsifier: if repetition and accuracy both move by less than noise after the vocabulary opens, then the vocabulary was
a cap on WHAT IT CAN SAY but not on the looping, and the loop story returns to decoding feedback alone.
