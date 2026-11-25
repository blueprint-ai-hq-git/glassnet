# 2026-11-25 - the stratified test was UNDER-POWERED, not a falsification

Source: lens/runs/STRATIFIED-VS-RANDOM.out (exit 0 on the third attempt), STRATIFIED-VS-RANDOM.json.

    n=25   random 9.0%   stratified 8.4%   gain -0.6
    n=100  random 28.0%  stratified 26.0%  gain -2.0
    n=400  random 54.6%  stratified 57.2%  gain +2.6

The script printed "FALSIFIER FIRED: guaranteed representation buys nothing at any count". **That conclusion is not supported
by the run**, and the tell is in its own subtype counts:

    n=25   random {causal 2, direct 23}    stratified {causal 2, direct 23}    IDENTICAL
    n=100  random {11, 89}                  stratified {9, 91}                2 apart
    n=400  random {33, 367}                 stratified {36, 364}              3 apart

The minority subtype is 9.1% of tens-carry pairs, and random sampling reproduces that proportion almost exactly at these
counts. Both arms drew essentially the same mixture, so no outcome could have distinguished them. A near-null experiment was
reported as a falsified hypothesis.

Correct label: **INADEQUATE_TEST**. Verdict logic now detects near-identical arms (subtype difference <= 3) and refuses to
call it a falsification.

To test representation properly, random sampling must have a real chance to MISS a subtype: a much rarer case, or counts low
enough that a 9% minority is often absent. That is the next version of this test, not a rerun of this one.

## Also settled: the two silent deaths

The same job died TWICE with zero arm output (log frozen at 188 bytes, no traceback, no exit line) while its 300-step smoke
version ran fine, and completed cleanly the third time when nothing else was using the GPU. The cause was my own concurrent
GPU training in the same window - two cupy processes. Recorded rule: one GPU job at a time, and a silent death with no
traceback is a resource kill, not a logic bug.
