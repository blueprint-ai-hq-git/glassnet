# Real video: does the readable video model work on actual footage?

**Date:** 2026-12-11 · **Script:** `lens/scripts/real_video_eval.py` · **Log:** `lens/runs/video/REAL-VIDEO-EVAL.json`

## Why this run exists

Every video number before today came from Fashion-MNIST items animated by whole-pixel translations. That is a clean test but
it proves nothing about real footage, and the owner said so plainly: test it on real video, so we know the model is not
worthless. This is that test, on his own clips.

Four clips, read-only, decoded by ffmpeg at 4 fps and 28x28 grey:

```
The Sift n.mov                 105 frames    102 windows
2026-11-15 10-16-50.mp4        960 frames    957 windows
2026-12-06 11-26-19.mp4        960 frames    957 windows
stickman-r3.mp4                 86 frames     83 windows
                               train 1,467 windows | held out 632 (last 30% of each clip, split by TIME)
```

## First attempt, and why it was thrown out

The first task was *predict the direction of the next movement* (still/right/left/up/down) with labels from phase
correlation. It scored **90.85% — exactly the do-nothing baseline (90.85%)**, because 288 of 317 held-out windows were
"still": his footage is mostly a static screen recording. A model that always answers "still" wins. That run is recorded here
as **degenerate and not a result**.

## The task that does have signal

*Will the next frame change a lot, or a little?* Two classes, threshold fitted on the TRAIN median only, labels computed from
pixel differences (`mean|frame(t+1) − frame(t)|`) — no human labels, no filenames, nothing about the future in the input.

## Result

```
headline accuracy        83.86%    (majority-class baseline 79.43% — inflated, see below)
BALANCED accuracy        76.44%    against 50.00% chance          <- the number that counts
per-class recall         [63.85%, 89.04%]
explain() residual        0.0e+00
names established         2 / 8    (is_bright 0.992, left_right_symmetric 0.953)
```

**Verdict in plain terms:** the readable video model **does transfer to real footage** — 76.4% balanced accuracy where
guessing gives 50%, on footage it never saw, with a mini-architecture (**one** 16-dim patch projection and eight named
concepts). It is not a toy that only works on my synthetic data. It is also **not** doing anything close to "understanding
what the video is about": it is judging whether the next frame will change, and it is much better at the majority class
(89%) than the minority (64%).

Names on real pixels are weak: only 2 of 8 concepts stay faithful, and the failures are familiar — `is_bright` and
`has_high_contrast` fire on each other (0.992 vs 0.949), exactly the collinearity problem diagnosed on the synthetic line.

## What "what is the video about" would actually need

Nothing in this architecture prevents it, but three things are missing and none of them are wiring:

1. **Labels at content level.** "What is it about" is a caption, and captions need a caption corpus. Self-supervised
   pixel tasks (this one) cannot produce them.
2. **A face/person-aware front-end.** His example was "me standing" — at 28x28 grey with one 7x7 patch projection, a person
   standing is a smudge. Real content concepts need real resolution and a front-end that can represent an object.
3. **A text decoder to say the caption in words** — that is the text line's job, and it already exists (42 named concepts,
   63.81% next-token accuracy against a 59.02% plain control).

So the honest roadmap for video-as-content is: front-end resolution first, then content labels, then the text decoder. The
temporal path proved today that the readable architecture survives real pixels at all, which was the open question.
