# Collision on the 16M arm: my script was replaced, a plain-SGD run took over my tag and log

Recorded 2026-11-08 08:50 IST, immediately after finding it. Facts first, then what was done, then what needs a human.

## What the tools show

    commit 064b9b9  (authored by the other agent loop, message about README charts)
                    lens/scripts/run_datascale_16m_nogate.sh  72 lines -> 7 lines
    file mtime      2026-11-08 08:46:33, 570 bytes, sha256 02592ed024f22d45...
    live process    train_chat.py --d 256 --window 32 --epochs 3 ... --no-gates --max-windows 16000000
                    --out datascale_16m_nogate        (no --method ours, no --opt-lr 1.0)
    its log         lens/runs/DATASCALE-16M-NOGATE.txt  - the same file my arm was told to write
    its header      "METHOD: standard (the old loop: plain SGD, our gates OFF)"
    my arm's log    had already recorded "NOGATE-16M INCOMPLETE 2026-11-07 21:52 rc=143" (SIGTERM, then the
                    machine went down; uptime at 08:47 was 43 minutes)

So one file now mixes two arms: a killed ours/relgrad attempt, and a live plain-SGD 16M run carrying the same tag and
the same log path. Nothing of mine was deleted: `docs/history/NOGATE-16M-PREDICTIONS.md`, the 4M seed row on STATUS,
`NOGATE-4M-SEEDS-RESULT.md` and the 8M rows all check out intact at 08:50.

## Why this is dangerous rather than merely untidy

`Y1-Y5` were written for **our step rule (relgrad)**: "VAL > 24.51 strict, lands 24.7-25.4, ppl < 87.55". A plain-SGD
run on 16M windows is a different optimiser, and at 500k the two differed by 2.24 pp (ours 22.05 vs SGD 19.81). A
grader that only reads numbers would have taken the SGD result, applied the relgrad thresholds, and printed a
confident verdict - a wrong conclusion attached to a right number, which is the exact failure this project keeps
guarding against.

## What was done about it (nothing destructive)

1. **This ladder's 16M arm got its own identity**: `lens/scripts/run_datascale_16m_ours.sh`, tag
   `datascale_16m_ours_s0`, log `DATASCALE-16M-OURS.txt`. Their script and their run are untouched - no revert war,
   and no data of theirs is stopped or deleted.
2. **The grader can no longer mix optimisers**: `datascale_ladder_grade.py` now carries `expect_method` per spec and
   refuses to score a log whose `METHOD:` line does not match, exiting 4 and naming both methods. Verified: pointed at
   the SGD log it prints
   `REFUSED: predictions assume METHOD containing 'OURS STEP RULE', log says: METHOD: standard (...)`.
   The five published specs still reproduce (20.81 / 22.05 / 23.74 / 23.92 / 24.51).
3. **The 16M spec now points at the ours log**, so a future run of the grader cannot silently grade the SGD arm.

## What is not yet decided, and needs Yahya

* The other loop rewrote a script that carried this ladder's pre-registered arm - whether by mistake or by intent is
  not visible from the repo. Either way, **two loops editing the same file names is a coordination hazard**, not a
  one-off: this is the second collision today (the first was the rc 126 inline launch).
* Its SGD 16M run is legitimate work and is being left alone. When it finishes it must be published as its own arm
  (`datascale_16m_std_s0`), **not** graded against Y1-Y5, and not merged into the gates-off ladder's table.
* My ours/relgrad 16M arm is prepared and will run after that trainer exits (one trainer at a time on a 6 GB card).

## Their run's numbers, recorded as theirs (do not merge into the ladder)

Measured from the mixed log at 09:15, and attributed to the other loop's plain-SGD configuration:

    ep 1/3  loss 4.7671  concept 0.8258  train 25.97%   VAL ppl 96.20  acc 27.27%   ASST 28.96%  (28:48 elapsed)

Two reasons this must not be read as a ladder result: the optimiser is plain SGD (this ladder uses our relgrad rule),
and no matched rung exists - the closest this ladder has is 8M *relgrad* at 24.51% VAL, which differs in both optimiser
and data. What it does say, and only as a hypothesis to test properly: plain SGD at 16M is already well above our
relgrad number at 8M, which is the opposite direction from 500k (ours 22.05 vs SGD 19.81, ours +2.24 pp). If that
holds, the relative advantage of our step rule shrinks with data - worth a matched arm, not a sentence.

Its tag is `datascale_16m_nogate`, log `DATASCALE-16M-NOGATE.txt` (sha of its script: 02592ed024f22d45..., commit
064b9b9). No verdict, no threshold, no publish until it is a properly registered arm.
