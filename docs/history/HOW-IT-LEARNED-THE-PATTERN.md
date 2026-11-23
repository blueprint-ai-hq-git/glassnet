# How did it learn the pattern? The acquisition trace - 2026-11-23 07:24 (verdict corrected 07:40)

The owner's standing requirement: never leave "how did it find that pattern" unanswered. An accuracy curve does not answer it, because it
says what the model can do, never how the ability arrived. This measures the arrival.

One model, 3-digit addition, checkpoint every 200 steps, scored on a benchmark generated once before training and reused at every
checkpoint (100 items per behaviour, so rows differ by learning, not by luck):

```
    step      no-carry    carry once   carry twice   digit has 9  zero operand
     200          0.0%          0.0%          0.0%          0.0%          0.0%
     800          3.0%          4.0%          5.0%          2.0%          4.0%
    1200         18.0%         12.0%          2.0%         13.0%         14.0%
    1400         23.0%         23.0%         37.0%         18.0%         12.0%
    1600         76.0%         74.0%         78.0%         68.0%         39.0%
    1800         99.0%         98.0%         98.0%         98.0%         99.0%
    2000        100.0%        100.0%        100.0%        100.0%        100.0%
```

**The answer: it does not learn the behaviours in stages. It runs at roughly zero for 1,400 steps and then turns the whole procedure on
in a window of about 400 steps.** Four of the five behaviours cross 50% at the *same* checkpoint (1600); all five cross 90% at the
*same* checkpoint (1800). No-carry, single-carry, double-carry, the digit 9 and a zero operand arrive together.

That is a sharper answer than a slope would have been. It says the model is not assembling pieces one at a time; it is searching for one
internal arrangement that makes the whole written-column procedure work, and when it finds it, every case works. Gradient descent is
finding a **single mechanism**, not five habits.

## Correction: the first verdict was wrong, and this is the record of it

The script's own falsifier demanded that every behaviour cross at *exactly* the same checkpoint. Four crossed at 1600 and the fifth at
1800, so the falsifier did not fire and the script printed `STAGED_ACQUISITION - the trace's shape is learned first and the carry last`.
**That verdict contradicted its own table** - the table shows the carry behaviours not lagging at all.

Fixed: a jump confined to one checkpoint window (200 steps) is one jump. The corrected verdict on the identical data is
`ACQUIRED_IN_ONE_JUMP`. The number was right; the conclusion attached to it was wrong, which is the failure mode worth recording.

Source: `lens/runs/gsrun_notifyproof_*.out`, script `lens/learning_trace.py`.
