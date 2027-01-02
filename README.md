<p align="center">
  <img src="docs/assets/glassnet-100m-arch.svg" alt="GlassNet 100M architecture (glassnet_ctx.py): BPE vocab 5,656, 2 local 256-token sliding-window blocks, shared 512-d fp16 latent bank (1,024 B/token), 6 global online-softmax blocks, GlassLayer top-2048 FFN, and read-only explain() hook" width="100%">
</p>

<h1 align="center">GlassNet</h1>

<p align="center">
  <b>A 100M-parameter chat language model built from scratch where you can X-ray every middle neuron.</b><br>
  26,293 of 49,152 sparse features carry names verified on fresh text. <code>explain()</code> prints the exact arithmetic behind an answer and tests whether those features causally matter.
</p>

<p align="center">
  <img alt="licence" src="https://img.shields.io/badge/licence-AGPL--3.0%20%2B%20commercial-blue">
  <img alt="params" src="https://img.shields.io/badge/params-100%2C357%2C640-informational">
  <img alt="probe" src="https://img.shields.io/badge/16--Q%20probe-16%2F16%20(11%2F11%20exact)-success">
  <img alt="verified names" src="https://img.shields.io/badge/verified%20names-53.5%25%20(26%2C293%2F49%2C152)-brightgreen">
  <img alt="context memory" src="https://img.shields.io/badge/context%20memory-1%2C024%20B%2Ftoken-purple">
  <img alt="from scratch" src="https://img.shields.io/badge/weights-from%20scratch-orange">
</p>

<p align="center">
  <a href="https://github.com/blueprint-ai-hq-git/glassnet"><img alt="GitHub Repo" src="https://img.shields.io/badge/Code-GitHub-181717?style=for-the-badge&logo=github"></a>
  <a href="https://huggingface.co/blueprint-ai-bot/glassnet-chat-100m"><img alt="Hugging Face Model" src="https://img.shields.io/badge/Weights-Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black"></a>
  <a href="https://github.com/blueprint-ai-hq-git/glassnet/releases/tag/v0.2.0"><img alt="Release v0.2.0" src="https://img.shields.io/badge/Release-v0.2.0-2ea44f?style=for-the-badge"></a>
</p>

<p align="center">
  <img src="docs/assets/model-card.png" alt="Historical GlassNet v0.4 model card from the earlier NumPy concept-layer engine" width="92%">
  <br><sub>Historical v0.4 card from the earlier NumPy concept-layer engine (<code>glassnet/</code>, 10,166-param image arm). Current release numbers for the 100M chat model (v0.2.0, AGPL-3.0 + commercial) are in the table below.</sub>
</p>

---

## What it is

- **Built from scratch on one 6 GB GPU (GTX 1660 Super):** own architecture (`glassnet_ctx.py`), own BPE tokenizer (vocab **5,656**), own licence-checked corpus (`DATA_LICENSES.md`), and **zero pretrained weights**. The 100M chat model is implemented in PyTorch; the separate `glassnet/` package holds the from-scratch NumPy concept-layer engine.
- **Size-invariant 1 KB/token context bank:** `d = 768`, `8` blocks (`2` local 256-token sliding-window ring blocks + `6` global online-softmax chunked-attention blocks), **one shared 512-d `fp16` latent per token = exactly 1,024 bytes/token** (`1M` tokens = `1.024 GB`; `3M` tokens = `3.072 GB`), tied embeddings, **100,357,640 params**.
- **Sparse, named middle neurons:** every block replaces a dense FFN with `GlassLayer` (`768 -> 6,144 -> 768`, hard `top-k = 2,048` active features per token per layer, `sigmoid` gate). Total: **49,152** features across 8 layers.
- **Fresh-text verified feature names:** **26,293 of 49,152 features (53.5 %)** survived an independent fresh-text check (**51,200** tokens not in the naming corpus, each name measured at its own reading level; **62.0 %** of the **42,407** fired candidates survived out of **42,582** checked; **17.0 %** were at chance). Unverified features print `unnamed`.
- **Causal `explain()`:** prints which features fired, their gate values, their contribution (`val * gate * ||W2 column||`), and where attention read — then runs **necessity** (turn reported features off), **random control** (turn the same number of random active features off), and **sufficiency** (leave only reported features on).
- **Failures published next to wins:** every experiment records its pre-registered bar and its falsifier. When a falsifier fires, it stays on the page.

---

## Try it in 60 seconds

```bash
git clone https://github.com/blueprint-ai-hq-git/glassnet
cd glassnet

# 1) a Python environment that is allowed to install packages
#    (on Ubuntu 24+ / Debian 12+ the system pip refuses: "externally-managed-environment", PEP 668)
python3 -m venv .venv && . .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch   # CPU wheel, ~200 MB, enough for the 100M chat
pip install huggingface_hub safetensors

# 2) download the 100M chat checkpoint (~383 MB)
hf download blueprint-ai-bot/glassnet-chat-100m --local-dir .

# 3) run greedy chat (--temp 0 is required; default 0.7 babbles at 100M)
export GLASSNET_TOPK=2048
python glassnet_chat.py --ckpt glassnet-100m-chat.safetensors --size 100M --temp 0 --xray

# 4) long context: the bank is 1,024 B/token, so a 1,000,000-token window costs 1.02 GB RAM
python glassnet_chat.py --ckpt glassnet-100m-chat.safetensors --size 100M --temp 0 --xray --ctx 1000000
```

**Troubleshooting the quickstart**
- `error: externally-managed-environment` from `pip install torch` → the system Python is locked
  (PEP 668). Use the `python3 -m venv` lines above, or `uv venv`, or activate an environment that
  already has torch (`source ~/some-env/bin/activate`) and run from there.
- `python3: No module named torch` → you are in the system Python, not the venv you created.
- `GLASSNET_TOPK` unset → the model runs with its training default (different feature cap) and the
  X-ray numbers will not match the table below. Always `export GLASSNET_TOPK=2048`.
- No GPU → add `CUDA_VISIBLE_DEVICES=""` (CPU works, slower: ingest ~280 tok/s, one short answer
  takes a few seconds).
- The checkpoint is `glassnet-100m-chat.safetensors` (418,813,568 bytes, 400 MB, 83 tensors, JSON header - not a pickle), `config.json` and `tokenizer.json`; `hf download` fetches all three. `glassnet_chat.py` also still reads a .pt if you have one (--ckpt x.pt).
  `tokenizer.json` next to it.

Inside the chat loop: `/explain` runs the causal explanation for the last question, `/xray` runs the read-only X-ray probe, `/stats` prints bank byte accounting (`1,024 B/token`), `/save` saves the transcript + latent bank, `/new` clears the stream, and `/quit` exits.

Two behaviour notes for this 100M checkpoint (both measured, 2027-01-01, `part2/chat_diag.py`):
- **It is single-turn.** In one shared stream the answers drift after a few turns, so the default is
  a *fresh bank per question*; pass `--multi` if you want the history kept.
- **Wording matters.** `What is 2 + 2?` → `It is 4.` but `what is 2+2` → `2+4` and `what is 2+2 man!`
  echoes the question. The chat loop therefore normalises common typing to the trained template
  (`what is 2+2 man!` → `What is 2 + 2?`) and prints `(sent as: ...)` so nothing is hidden;
  `--no-clean` sends your text exactly as typed.
- **No recall across turns** (measured 0/10 on a 100k-token haystack): `What was my question
  again?` gets a generic answer. `--ctx 1000000` allocates the 1M-token bank (1.02 GB RAM); it
  stores the history at 1,024 B/token, the model just does not read far back yet.

Run `explain()` standalone on CPU (no GPU required):

```bash
CUDA_VISIBLE_DEVICES="" GLASSNET_TOPK=2048 \
  python explain_chat.py --ckpt lens/runs/roll-ANSCOVK2048-100M/best.pt --size 100M --q "What is 2 + 2?"
```

---

## Measured numbers (2026-12-31)

Shipped checkpoint: **`roll-DIST2-100M/final.pt`** (step 8,000), greedy decoding unless noted.

| Metric | Measured value | Source |
|---|---|---|
| Parameters (`glassnet_ctx.py`, `100M`, `vocab=5,656`) | **100,357,640** | `glassnet_ctx.py` |
| 16-question probe — exact checkable | **11/11** | [`lens/runs/DIST2-VERDICT.txt`](lens/runs/DIST2-VERDICT.txt) |
| 16-question probe — content (read by hand) | **16/16** *(previous S1: 11/16)* | [`lens/runs/DIST2-VERDICT.txt`](lens/runs/DIST2-VERDICT.txt) |
| Times-table 1..12 (`table20`) | **13/14** | [`lens/runs/DIST2-VERDICT.txt`](lens/runs/DIST2-VERDICT.txt) |
| Interpolation (`x+y`, `x·y` off the table) | **10/10** | [`lens/runs/DIST2-VERDICT.txt`](lens/runs/DIST2-VERDICT.txt) |
| Unseen arithmetic 13..20 (`extrap`) | **2/10** | [`lens/runs/DIST2-VERDICT.txt`](lens/runs/DIST2-VERDICT.txt) |
| Speech stop-by-EOS / loops | **5/5 stop, 0/5 loops** | [`lens/runs/DIST2-VERDICT.txt`](lens/runs/DIST2-VERDICT.txt) |
| Held-out chat CE (final / best) | **3.2622** final / **3.2432** best *(start 3.2363; previous S1: 3.11020)* | [`lens/runs/DIST2-VERDICT.txt`](lens/runs/DIST2-VERDICT.txt) |
| Verified feature names *(measured on `roll-ANSCOVK2048-100M/best.pt`, k=2048)* | **26,293 / 49,152 (53.5 %)**<br>42,582 checked · 42,407 fired · 62.0 % survived · 17.0 % at chance | [`lens/runs/NAMES-COVERAGE-20261231.md`](lens/runs/NAMES-COVERAGE-20261231.md)<br>[`lens/runs/NAMES-FRESH-VERIFY-LEVEL-ALL.json`](lens/runs/NAMES-FRESH-VERIFY-LEVEL-ALL.json) |
| Context memory law | **1,024 B/token** exact (`2,048` tok = `2.10 MB`; `1M` = `1.024 GB`; `3M` = `3.072 GB`) | [`lens/runs/ctx-memory-bench.txt`](lens/runs/ctx-memory-bench.txt) |
| Recall over 100,000-token haystack | **0/10** *(ingest 1,317 tok/s, 75.9 s)* | [`lens/runs/DIST2-RECALL100K.txt`](lens/runs/DIST2-RECALL100K.txt) |
| Recall over 32,000-token haystack | **0/10** *(ingest 709 tok/s, 45.1 s)* | [`lens/runs/DIST2-RECALL32K.txt`](lens/runs/DIST2-RECALL32K.txt) |
| Short-context needle control (adjacent / 800-away) | **0/10** / **0/10** *(prefix 984 / 1,784 tok)* | [`lens/runs/DIST2-SHORTCTL.txt`](lens/runs/DIST2-SHORTCTL.txt) |
| Teacher-forced needle probe (mean log P gold) | `-5.1887` correct · `-5.2326` counterfactual · `-6.6079` absent · `-4.0419` inline | [`lens/runs/DIST2-TFPROBE.txt`](lens/runs/DIST2-TFPROBE.txt) |

> **Pre-registered falsifier status (DIST2):** 7 of 7 pre-registered pass bars cleared, and the OR-ed falsifier (`probe_all < 9/11 OR best chat CE > 3.2363`) **FIRED on the CE clause only** (`best 3.2432` vs `3.2363` start; `probe_all` was `11/11`). Both facts stand: the fact drill raised probe content from `11/16` (S1) to `16/16` and interpolation to `10/10`, while narrowing the chat distribution (`3.11020` → `3.2622` final CE).

---

> [!WARNING]
> ### Honest limits
>
> - **Unseen arithmetic (13..20): `2/10`.** Times-table (`13/14`) and off-table interpolation (`10/10`) do not extrapolate reliably to larger unseen pairs.
> - **Long-context recall is `0/10`:** **0/10** at 100,000 tokens, **0/10** at 32,000 tokens, and **0/10** with the needle placed directly before the question (`984`-token prefix). Those zeros are the floor of the test format — the model was trained on ~1,024-token windows and does not bind the needle value to context (`-5.19` gold vs `-5.23` counterfactual vs `-6.61` absent).
> - **2.9M-token recall run not finished:** attention over the latent bank is `O(N^2)` (~14 h projected), so the run is queued rather than complete.
> - **Chat distribution narrowed:** held-out chat CE is **3.2622** final / **3.2432** best, worse than the previous S1 checkpoint's **3.11020**.
> - **Multi-turn chats drift:** after a few turns in one stream the model drifts toward earlier questions. Use one question per fresh stream (`/new`) and always pass **`--temp 0`**.
> - **Verified-name scope:** `CTX-FEATURE-NAMES-VERIFIED.json` was measured on `roll-ANSCOVK2048-100M/best.pt` (`top-k = 2048`). A name is a token-lift fact at the feature's reading level (`top-8`, `top-16`, `top-64`, `prev`, `next`), not a claim about every activation in the model's full `top-2048`.

---

## How `explain()` works

`explain_chat.py` runs five steps against any question with the read-only `ablate_feats` hook in `glassnet_ctx.py` (when `ablate_feats=None`, the forward pass is untouched):

1. **PRE-ANSWER** — top-5 next tokens and raw logits before speaking.
2. **PATH** — top-4 features per layer ranked by `|val * gate| * ||W2 column||`, with verified names from `lens/runs/CTX-FEATURE-NAMES-VERIFIED.json` (else `unnamed`) and attention read sites.
3. **NECESSITY** — turns exactly those reported features off and measures the answer score drop.
4. **CONTROL** — turns the same number of random active features off for comparison.
5. **SUFFICIENCY** — leaves *only* the reported features on and checks whether the answer survives.

Real CPU output run directly in this repo (`roll-ANSCOVK2048-100M/best.pt`, step `17749`, `best_val 3.1102031469345093`):

```console
$ CUDA_VISIBLE_DEVICES="" GLASSNET_TOPK=2048 /home/yahya/hermes-env/bin/python explain_chat.py \
    --ckpt lens/runs/roll-ANSCOVK2048-100M/best.pt --size 100M --q "What is 2 + 2?"
[GLASSNET_TOPK] top-k override 2048 -> 2048 (only the feature cap changes)
checkpoint lens/runs/roll-ANSCOVK2048-100M/best.pt | step 17749 | best_val 3.1102031469345093 | device cpu

==============================================================================
QUESTION: What is 2 + 2?
==============================================================================
[1] PRE-ANSWER  top-5 next tokens:
      'It'          34.8%   (raw score 13.832)
      '4'           30.9%   (raw score 13.713)
      'The'          8.8%   (raw score 12.455)
      '6'            7.6%   (raw score 12.308)
      '3'            5.1%   (raw score 11.909)
    -> it said 'It' (score 13.832)

[2] PATH  top 4 features per layer at the answer position
  L0 (local) | read: '<assistant>:' 62%, '+' 28%, '?' 5%
       feature #172   gate 0.89  contribution 2.12  | unnamed
       feature #1161  gate 0.83  contribution 1.44  | unnamed
       feature #4531  gate 0.73  contribution 0.80  | unnamed
       feature #185   gate 0.73  contribution 0.73  | fires mostly on token '<assistant>:' (lift 599.5x, held-out share 1.00)
  L1 (local) | read: '+' 25%, '?' 23%, '2' 19%
       feature #6134  gate 0.94  contribution 1.09  | fires mostly on token '<assistant>:' (lift 107.3x, held-out share 0.19)
       feature #3443  gate 0.91  contribution 0.92  | unnamed
       feature #5128  gate 0.90  contribution 0.87  | fires mostly on token 'including' (lift 312.6x, held-out share 0.07)
       feature #1115  gate 0.84  contribution 0.66  | fires mostly on token '<assistant>:' (lift 78.7x, held-out share 0.10)
  L2 (global) | read: tok#6 '?' 44%, tok#7 '<assistant>:' 19%, tok#1 'What' 13%
       feature #4931  gate 0.94  contribution 1.07  | unnamed
       feature #1630  gate 0.92  contribution 0.88  | fires mostly on the token just BEFORE 'the' (lift 4.2x, held-out share 0.10)
       feature #1242  gate 0.91  contribution 0.84  | fires mostly on token 'at' (lift 95.9x, held-out share 0.03)
       feature #3173  gate 0.93  contribution 0.83  | unnamed
  L3 (global) | read: tok#5 '2' 27%, tok#3 '2' 24%, tok#6 '?' 19%
       feature #3599  gate 0.99  contribution 1.71  | fires mostly on token '<assistant>:' (lift 602.4x, held-out share 1.00)
       feature #2552  gate 0.99  contribution 1.70  | unnamed
       feature #5853  gate 0.98  contribution 1.38  | unnamed
       feature #2183  gate 0.97  contribution 1.37  | fires on token 'and' (lift 6.9x, held-out share 0.13)
  L4 (global) | read: tok#3 '2' 60%, tok#5 '2' 13%, tok#0 '<user>:' 10%
       feature #285   gate 0.99  contribution 1.82  | unnamed
       feature #4456  gate 0.99  contribution 1.72  | unnamed
       feature #234   gate 0.98  contribution 1.55  | unnamed
       feature #5519  gate 0.98  contribution 1.42  | unnamed
  L5 (global) | read: tok#3 '2' 25%, tok#5 '2' 25%, tok#0 '<user>:' 20%
       feature #2453  gate 1.00  contribution 2.29  | unnamed
       feature #1811  gate 1.00  contribution 2.27  | unnamed
       feature #4414  gate 1.00  contribution 2.04  | fires mostly on token 'j' (lift 202.8x, held-out share 0.17)
       feature #2426  gate 0.99  contribution 1.79  | unnamed
  L6 (global) | read: tok#3 '2' 34%, tok#5 '2' 16%, tok#1 'What' 12%
       feature #3224  gate 0.99  contribution 2.05  | fires mostly on token 'di' (lift 86.4x, held-out share 0.04)
       feature #1401  gate 0.99  contribution 2.05  | unnamed
       feature #4198  gate 1.00  contribution 2.00  | unnamed
       feature #4606  gate 0.99  contribution 1.99  | unnamed
  L7 (global) | read: tok#0 '<user>:' 28%, tok#6 '?' 21%, tok#7 '<assistant>:' 20%
       feature #283   gate 1.00  contribution 3.82  | fires mostly on token '.' (lift 28.0x, held-out share 0.10)
       feature #963   gate 1.00  contribution 3.01  | fires mostly on token '.' (lift 32.1x, held-out share 0.11)
       feature #1051  gate 1.00  contribution 3.01  | unnamed
       feature #3501  gate 1.00  contribution 2.58  | unnamed

[3] NECESSITY  the reported features switched OFF:
    answer 'It' score 13.832 -> 13.124   drop 0.709   new top-1 '4'
[4] CONTROL    same number of RANDOM active features off:
    drop -0.017   (reported-features drop is -41.778x the control)
[5] SUFFICIENCY  only the reported features left on:
    answer score 5.932 (was 13.832) -> dropped   (top-1 now '2')

[6] VERDICT: reported top-4-per-layer features carry 5.1% of the answer score (drop 0.709 of 13.832); control -0.017
    -> DIRECTIONAL: the reported features are the right ones (control ~0) but they carry only 5.1% of the score; the magnitude is spread over the 1,024 active features (see explain_sweep.py for the sweep)
```

---

## Tests

```bash
python tests/test_gradcheck.py       # GATE 1: PASS
python tests/test_library.py         # 7/7 passed
python tests/test_regressions.py     # 4/4 passed
python tests/test_ckpt_guard.py      # 4/4 PASS
T3M_K=9 python tests/test_readable.py  # 10/10 passed
```

---

## Repo map

| Path | What it is |
|---|---|
| [`glassnet_ctx.py`](glassnet_ctx.py) | 100M architecture: local 256-tok ring + shared 512-d `fp16` latent bank (`1,024 B/token`) + global online-softmax blocks + `GlassNetStream` |
| [`glass_layer.py`](glass_layer.py) | Sparse `top-k` gated FFN (`GlassLayer`) and matched dense control (`StandardFFN`) |
| [`explain_chat.py`](explain_chat.py) | Causal `explain()` for `GlassNetCtx` (pre-answer top-5, feature path, necessity, control, sufficiency) |
| [`glassnet_chat.py`](glassnet_chat.py) | Terminal chat loop over the tiered KV bank (`--temp 0`, `--xray`, `/explain`, `/stats`, `/save`) |
| [`bench_ctx_memory.py`](bench_ctx_memory.py) | CPU benchmark checking the exact `1,024 B/token` latent-bank law and ingest speed |
| [`bpe.py`](bpe.py) | Own BPE tokenizer (vocab `5,656`, model file `data/chat/tokenizer.json`) |
| [`glassnet/`](glassnet) | Separate from-scratch NumPy concept-layer engine (tensors, autograd, optimiser, surgery, audits) |
| [`tests/`](tests) | Unit, gradient, library, checkpoint-guard, regression, and readability tests |
| [`demo/`](demo) | Standalone `explain()` demo for the published 13-wire concept-layer checkpoint |
| [`lens/runs/`](lens/runs) | Verdicts, recall logs, memory benchmark, and verified feature-name tables |
| [`docs/RESEARCH-LOG.md`](docs/RESEARCH-LOG.md) | Complete chronological research log moved verbatim from the previous README |
| [`docs/RELEASE-v0.2.0.md`](docs/RELEASE-v0.2.0.md) | v0.2.0 release notes and stated limits |
| [`docs/ANNOUNCE-2026-12-31.md`](docs/ANNOUNCE-2026-12-31.md) | Short announcement copy and explicit "what not to claim" list |
| [`DATA_LICENSES.md`](DATA_LICENSES.md) · [`MODELS.md`](MODELS.md) · [`STATUS.md`](STATUS.md) | Dataset licences, model index, and full chronological measurement ledger |

*Note: this repository contains the public Part 1 only. Part 2 is private and not in this repo.*

---

## Research log (chronological)

All earlier sections, tables, corrections, failed hypotheses, and earlier NumPy concept-layer experiments from the previous `README.md` are preserved verbatim in **[`docs/RESEARCH-LOG.md`](docs/RESEARCH-LOG.md)**. Nothing was deleted or altered.

---

## Licence

Code, weights, and documentation are licensed under **[AGPL-3.0](LICENSE)**, with a **commercial licence** available as an alternative for closed-source or hosted deployments that cannot accept the AGPL obligations. See [`COMMERCIAL.md`](COMMERCIAL.md), [`CLA.md`](CLA.md), and [`MONETISATION.md`](MONETISATION.md).
