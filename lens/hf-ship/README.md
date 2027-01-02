---
license: agpl-3.0
language:
  - en
tags:
  - glassnet
  - interpretability
  - from-scratch
  - chat
---

# GlassNet 100M chat — the readable chat checkpoint

A 100M-parameter chat language model whose feed-forward middle is a **sparse top-k concept layer**
you can read, switch off and hold to numbers. Companion to
[blueprint-ai-hq-git/glassnet](https://github.com/blueprint-ai-hq-git/glassnet) (code, recipes,
gates, failed hypotheses).

- Architecture: `glassnet_ctx.py` — d=768, 8 blocks, 256-token local ring + one shared 512-d
  fp16 latent per token (**EXACTLY 1,024 bytes/token**, bank lives in RAM), own BPE
  (vocab 5,656, `tokenizer.json`), **top-k = 2048** features per token per layer
  (set `GLASSNET_TOPK=2048`), 100,357,640 parameters.
- Checkpoint: `glassnet-100m-chat.safetensors` (safe tensors — no pickle) + `config.json`,
  identical weights to `roll-DIST2-100M/final.pt`, step 8,000 of the DIST2 continuation
  (updated 2026-12-31 / exported 2027-01-02). Lineage:
  `roll-ANSCOVK2048-100M/best.pt` → interpctrl → interpctrl2 → DIST1 (facts pool, +1,438 curated
  fact rows) → **DIST2** (8,000 more steps, lr 5e-6, same pool).
  File: 83 tensors, 418,813,568 bytes (400 MB); `head.weight` and `emb.weight` are the same tied
  tensor, stored twice in the file (17 MB duplicate) because safetensors forbids shared storage.

## Measured numbers (held-out, greedy / CE) — 2026-12-31, DIST2 final

| metric | DIST2 final | previous publish (S1, ANSCOVK2048) | source |
|---|---|---|---|
| 16-question probe, exact (11 checkable) | **11 / 11** | 7 / 11 | `lens/runs/dist2_final_probe.txt` |
| 16 answers correct in content (read by hand) | **16 / 16** | 11 / 16 | same, read by hand |
| arithmetic table 1..12 | **13 / 14** | 11 / 14 | `lens/runs/DIST2-FINAL-ARITH.json` |
| arithmetic "interp" (x+y, x·y from the table) | **10 / 10** | — | same |
| arithmetic never trained (13..20) | 2 / 10 | 3 / 10 | same, stated not hidden |
| stops by itself (`<eos>`) | **5 / 5**, loops 0 / 5 | 5 / 5, loops 0 / 5 | `lens/runs/dist2_final_gate.txt` |
| held-out chat CE | 3.2622 (best 3.2432) | **3.11020** | `dist2_run.log`, `pool_meta.json` |

Honest reading: the fact/arithmetic-drill arms make the answers a user actually asks right
(16/16 here vs 11/16 before) while the held-out chat cross-entropy is **worse** than the
S1 checkpoint (3.26 vs 3.11) — the drill narrows the chat distribution slightly.
Falsifier note: DIST2's pre-registered falsifier clause (best chat CE > 3.2363 start) FIRED;
all seven ability bets passed. Both numbers are reported (`lens/runs/DIST2-VERDICT.txt`).

## Context: 1,024 bytes per token, measured — but recall at distance is NOT there

`bench_ctx_memory.py` on this checkpoint (CPU, `lens/runs/ctx-memory-bench.txt`):
latent bank = tokens × 1,024 B exactly (2,048 tokens → 2.10 MB; 1M tokens → 1.024 GB,
3M → 3.072 GB), RSS flat after the `ingest()` `torch.no_grad()` fix (commit `65a4dea`).

**Recall measured 2026-12-31 on this checkpoint: 100,000-token haystack → 0/10 hits, and
32,000-token haystack → 0/10 hits** (`lens/runs/DIST2-RECALL100K.txt`, ingest 1,317 tok/s;
`lens/runs/DIST2-RECALL32K.txt`, 709 tok/s). The control: with the needle *directly before the
question* (gap 0 tokens, 984-token stream) the model still scores **0/10**, and **0/10** with the
needle 800 tokens back (`lens/runs/DIST2-SHORTCTL.txt`) — it does not answer these needle
questions in this format even with the needle at hand, so these runs are not a distance effect.
The bank stores history at 1 KB/token; the model was trained on ~1,024-token contexts and
answers with generic text.
The 2.9M-token run was abandoned for time (O(N²) attention over the bank: 800k tokens = 67 min
→ ~14 h) and remains a queued, resumable job.

## Names

`explain_chat.py` loads only names that survived a fresh-text check (51,200 tokens from rows
not in the naming corpus): **26,293 of 49,152 features (53.5 %)** verified; the rest print
`unnamed`.

## How to run

```bash
git clone https://github.com/blueprint-ai-hq-git/glassnet
cd glassnet
python3 -m venv .venv && . .venv/bin/activate     # Ubuntu 24+ system pip is locked (PEP 668)
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install huggingface_hub safetensors
hf download blueprint-ai-bot/glassnet-chat-100m --local-dir .
export GLASSNET_TOPK=2048          # this checkpoint was trained at top-k 2048
python glassnet_chat.py --ckpt glassnet-100m-chat.safetensors --size 100M --temp 0 --xray
```

Files in this repo:

| file | bytes | what |
|---|---|---|
| `glassnet-100m-chat.safetensors` | 418,813,568 | the 100,357,640-parameter weights (fp32, 83 tensors, JSON header) |
| `config.json` | 552 | architecture + the exact run command |
| `tokenizer.json` | 122,289 | the 5,656-token BPE this model was trained with |
