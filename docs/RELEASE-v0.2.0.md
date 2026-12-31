# GlassNet v0.2.0 — 100M chat checkpoint with verified feature names (2026-12-31)

Shipped checkpoint: `roll-DIST2-100M/final.pt` (step 8,000 of the DIST2 continuation).
HF: https://huggingface.co/blueprint-ai-bot/glassnet-chat-100m

## Measured on the shipped checkpoint (greedy)

- 16-question probe: **11/11** checkable exact; **16/16** answers correct in content (read by hand)
- times-table 1..12: **13/14**; interpolation (x+y, x·y off the table): **10/10**; unseen 13..20: **2/10**
- speech: stops by itself **5/5**, loops **0/5**
- held-out chat CE: **3.2622** final / **3.2432** best (pre-registered CE-bar falsifier FIRED — kept on record)
- verified feature names: **26,293 of 49,152 (53.5 %)** survived an independent fresh-text check
  (51,200 tokens from rows not in the naming corpus, each name measured at its own reading level)
- context memory: **1,024 bytes/token exact** (2,048 tokens = 2.10 MB; 1M tokens = 1.024 GB;
  3M = 3.072 GB); streaming `ingest()` no_grad memory leak fixed (RSS flat, `65a4dea`)

## Stated limits (not hidden)

- recall over a long history: **0/10** on a 100k-token haystack, 0/10 at 32k, 0/10 even with the
  needle right before the question; teacher-forced probe shows the value never binds to context
  (−5.19 gold vs −5.23 counterfactual vs −6.61 no needle). The bank stores history in 1 KB/token;
  the model was trained on ~1,024-token windows and does not read the far context.
- unseen arithmetic (13..20): 2/10
- held-out chat CE 3.26 is worse than the previous checkpoint's 3.11 (the fact drill narrows the
  chat distribution)
- 2.9M-token recall run not finished (O(N²) attention over the bank: ~14 h) — queued, resumable

## Tests

`tests/test_gradcheck.py` GATE 1 PASS · `tests/test_library.py` 7/7 ·
`tests/test_regressions.py` 4/4 · `tests/test_ckpt_guard.py` 4/4

## Files

- `docs/ANNOUNCE-2026-12-31.md` — announcement text + what-not-to-claim
- `lens/runs/DIST2-VERDICT.txt`, `lens/runs/DIST2-RECALL100K.txt`, `lens/runs/ctx-memory-bench.txt`
- `lens/runs/NAMES-FRESH-VERIFY-LEVEL-ALL.json`, `lens/runs/CTX-FEATURE-NAMES-VERIFIED.json`
