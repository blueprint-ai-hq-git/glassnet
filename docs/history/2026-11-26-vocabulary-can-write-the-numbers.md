# 2026-11-26 - the vocabulary can write the numbers: only 0.55% of number occurrences are unrepresentable

The arithmetic probe found "4 * 6000 =" answered `<unk>`, which suggested the 12,000-token vocabulary might not contain the numbers
the solutions need. If so, no amount of training could produce them - a representational cap. Measured directly
(`tools/probe_number_vocab.py`), on the same corpus and vocabulary the solver used:

    numbers written by solutions        3,329,199 occurrences, 3,856 distinct
    distinct numbers MISSING from vocab 2,510 (65.1%)
    number OCCURRENCES unwritable       18,295 = 0.55%

    by length      distinct   occurrences   of which unwritable
    1 digit              10     1,701,049        0.0%
    2 digits            100     1,124,178        0.0%
    3 digits            882       369,453        0.6%
    4 digits          1,418       100,337        6.6%
    5+ digits         1,446        34,182       27.6%

    final answers that are pure numbers     3 of 200 (1.5%) cannot be written at all

## What this settles, and what it does not

**The vocabulary is not the wall.** 99.45% of the number occurrences in the corpus can be written, and only 1.5% of purely numeric
final answers are unrepresentable. The `<unk>` in the probe was therefore the model failing on a token that exists, not a token that
is missing.

It does confirm a real, narrower limitation worth remembering: **intermediate large numbers are the weak spot** - 6.6% of 4-digit and
27.6% of 5-digit occurrences are unwritable, while 1- and 2-digit numbers are 100% covered. A compound solution that passes through a
large intermediate result can be forced to emit `<unk>` even when its final answer is writable.

## Hypothesis count for the maths line today

    capacity / architecture   RULED OUT   100.00% train acc on 200 solutions (loss 0.0053)
    arithmetic                RULED OUT   repairing every visible sum: 2.4% -> 2.4%
    window 32 too small       FALSIFIED   128 made it worse: 2.4% -> 0.4% (confounded by fixed lr, my error)
    vocabulary too small      RULED OUT   99.45% of number occurrences writable, 1.5% of numeric answers not
    training budget/schedule  RUNNING     10 epochs with lr decay; VAL acc plateaued at 42.6% by epoch 6 and VAL ppl then RISES
                                          (38.93 -> 55.59 -> 73.75) while train acc reaches 97.78% - overfitting, not learning
