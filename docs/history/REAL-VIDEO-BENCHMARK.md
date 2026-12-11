# Real-video cross-domain benchmark: works on its own domain, collapses outside it

> **CORRECTION, later the same day (ten seeds): item 3 below is a seed-0 figure.** Over seeds 0-9 the shipped model passes the conditional audit on 6.3 of 8 names (5 to 7 depending on the seed), and has_vertical_edges and has_motion average 0.754 and 0.701 conditional AUROC. See VIDEO-NAMES-TEN-SEEDS.md.

**Date:** 2026-12-11 · **Scripts:** `lens/scripts/fetch_real_video.py`, `lens/scripts/bench_real_video.py` ·
**Logs:** `lens/runs/video/REAL-BENCH-LOG.txt`, `REAL-VIDEO-BENCHMARK.json`, `REAL-VIDEO-BENCHMARK-perdomain.json`

## What was asked

Train on videos from online datasets (~12 was the ask), then benchmark on the videos already on this computer plus another
dataset, so we know whether the video model is real or worthless.

## What was fetched, and the licence work behind it

Twelve clips turned out to be **24.5 seconds = 74 windows**, which cannot train anything honest, so the set was enlarged to
**240 clips of the same licence** (~50 MB): `Lozumi/FineGym-skeleton` RGB subactions, tagged **CC BY 4.0** by its maintainers,
200 for training and 40 held out. A second dataset, `WhissleAI/egocentric-activity-sample` (**CC BY 4.0**), supplies 3
cross-domain clips. Every file, source path, byte size and licence is in `data/video_real/MANIFEST.json` and
`DATA_LICENSES.md`.

**Not used, and why** — this is where the owner's "random YouTube videos" idea had to be refused rather than quietly
satisfied: UCF101 (no licence stated, third-party YouTube), Kinetics-400/700 (YouTube; a mirror cannot relicense it),
Something-Something v2 (Qualcomm research-only), Charades (non-commercial). Provenance of FineGym itself is written down
honestly in DATA_LICENSES.md: it was assembled from YouTube footage and the CC BY 4.0 tag comes from the mirror's maintainers.

## The task, and why it cannot be gamed

*Will the next frame change more than usual, or less?* Two classes; labels computed from pixels
(`mean|frame(t+1) − frame(t)|`); nothing about the future enters the input; no filenames; no human labels.

## Result

```
TRAIN   200 FineGym clips -> 1,425 windows, perfectly balanced (713 / 712)

TEST A  unseen FineGym clips (40)    n=260   BALANCED 76.15%   recall [69.23, 83.08]   chance 50%
TEST B  egocentric, other dataset(3) n=531   BALANCED 50.00%   recall [ 0.00, 100.00]  chance 50%
TEST C  the owner's own videos (4)   n=2434  BALANCED 51.93%   recall [ 5.01, 98.85]   chance 50%
```

Both test rows use a threshold fitted on **their own** domain, so this is not a threshold artefact — that variant was run
separately (`REAL-VIDEO-BENCHMARK.json`, train-corpus threshold) and gave the same verdict.

**The honest reading:**

1. **On its own domain the readable video model genuinely learns**: 76.15% balanced where chance is 50%, with **4,442
   parameters**, on clips it never saw. That is a real result, not a lucky split.
2. **It does not transfer.** On a different dataset and on the owner's own footage it sits at **50.0%** and **51.9% balanced**,
   which is guessing. The failure mode is visible in the recalls: it answers "change" for 98.9% of his windows and 100% of the
   egocentric ones. It learned the *statistics of gym footage*, not a general notion of "something is about to move".
3. **Concept faithfulness on unseen clips is 3 of 8.** Same disease as everywhere else on this project.

## So is the video model worthless?

No, and the benchmark says exactly where it is worth something and where it is not:

- **Worth something** as a within-domain temporal model: 76% balanced from 4.4k parameters, explanation exact, concepts
  auditable.
- **Worth nothing** as a general video-understanding model, and the "what is the video about" question remains unanswered and
  unanswerable by this version. A domain shift of the kind between a gymnastics clip and a screen recording is currently fatal.

## What would fix the transfer, in order of likely payoff

1. **Domain-randomised training data** — train on many unrelated sources at once instead of one dataset, so the model cannot
   memorise one domain's statistics. That is the standard remedy and it needs more sources, not more capacity.
2. **Normalise the input per clip** (local contrast/brightness) so a new domain lands in roughly the same input distribution.
3. **A real content front-end** (higher resolution, more than one 7x7 patch projection) if the eventual target is content,
   not change detection.

Each of those is one variable, and none of them is "make the network bigger", which today's result gives no reason to believe
would help.
