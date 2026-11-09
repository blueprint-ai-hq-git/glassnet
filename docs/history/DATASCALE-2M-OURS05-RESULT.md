# 2M with our rule at opt-lr 0.5: 24.81% - the step effect grows with data, and the crossing moves up

`DATASCALE-2M-OURS05.txt`, finished 10:41:33, exit 0, three epochs, `METHOD: OURS STEP RULE`, `--opt-lr 0.5`, gates off.

    2M windows, gates off, seed 0, 3 epochs, our rule at --opt-lr 0.5
    VAL    24.81%      ppl 99.79      concepts 36/36
    our 1.0 arm at the same rung: 23.12% / ppl 104.71
    plain SGD at the same rung:   25.10% / ppl 133.41
    path   24.28 (120.20) -> 25.13 (104.21) -> 24.81 (99.79)   [best checkpoint ep2, final ep3]

## C1-C5

| # | prediction | result | verdict |
|---|---|---|---|
| C1 | beats 23.12, lands 24.0-26.0 | **24.81%** (+1.69) | **PASS** on both |
| C2 | crossing test vs SGD 25.10, no call inside 1.0 pp | **-0.29 pp** | **TOO CLOSE TO CALL** |
| C3 | concepts 36/36 | 36/36 | **PASS** |
| C4 | ppl < 104.71 | 99.79 | **PASS** |
| C5 | 0 gate lines, METHOD ours, step 0.5 | 0 / ours / 0.5 | **PASS** |

## The finding this arm completes: the step effect is not constant, it grows with data and saturates

    500k   +0.92 pp
    2M     +1.69 pp
    4M     +2.03 pp
    8M     +2.12 pp
    16M    +2.18 pp

Five rungs, one parameter changed, a clean monotone. My earlier sentence - "a constant handicap of ~2.2 pp" - was wrong in both
directions: it was never constant, and at the bottom it was half the size. The corrected statement is that **the value of a
smaller step rises with the amount of data and flattens near 2.2 pp by 4M**, which is what you would expect if the step matters
most when there are enough updates for its effect to accumulate.

## And it moves the crossing up, at matched settings

Comparing like settings (our 0.5 arm against SGD's default) rather than our handicapped 1.0 arm:

    500k    ours 22.97   SGD 19.81    ours +3.16
    2M      ours 24.81   SGD 25.10    level (-0.29, inside one seed)
    4M      ours 26.00   SGD 26.51    level (-0.51, inside one seed)
    16M     ours 26.76   SGD 28.30    SGD +1.54

So at matched steps the ordering is: **ours clearly ahead at 500k, level at 2M and 4M, SGD ahead at 16M**. The crossing between
the rules sits between 4M and 16M - not between 500k and 2M, which is what the 1.0-only table suggested this morning. Both
sentences were written down as results arrived; this one supersedes the earlier one because it compares settings that are
actually matched.

C2 deliberately made no call: -0.29 pp is inside the 1.0 pp margin, so "level" is the finding, not "ours is behind" - and
the arm's own path makes that point sharper than the final number does: it peaked at **25.13 / 104.21 on epoch 2** and
came back to 24.81 on epoch 3, so this arm is *above* SGD's 25.10 at its best checkpoint and below it at its final one.
Which of those two is 'the' number is a convention, and the convention in this project has been the final VAL; quoting
the best checkpoint for ours while quoting SGD's final would be exactly the kind of cherry-pick this log exists to stop.

## Limits

* One seed per cell; 2M has no measured spread in this project, and a -0.29 pp difference cannot be resolved by one arm.
* The 4M "level" is -0.51 pp, also inside one seed, so the same caveat applies there.
* Gates off, d=256, 3 epochs. 8M has no SGD arm at all yet, which is the hole this table still has.
