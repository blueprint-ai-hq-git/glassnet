# Published models

These are the checkpoints we have actually published, with the number each one measured. Every
figure traces to a log line in `docs/history/`. **All of them are experimental: none can hold a
conversation, and none should be used in a product.** The context window is 32 tokens.

| model | architecture | held-out next-token accuracy | safetensors sha256 |
|---|---|---|---|
| [`glassnet-d512-ext6-37pct`](https://huggingface.co/blueprint-ai-hq-main/glassnet-d512-ext6-37pct) | d=512, 15,567,566 params | 37.37% by position / 28.57% legacy by-id | `55b80baebd7c57584e5aed6cdb240f913a76332de3848c479177688b202b853d` |
| [`glassnet-d256-2m-24pct`](https://huggingface.co/blueprint-ai-hq-main/glassnet-d256-2m-24pct) | d=256, 5,908,686 params | 24.20% | `794636c8831092dc967f83ee5c16c683f3502f37191649405801e02e16d8233d` |

## How to load one without PyTorch

```bash
pip install numpy safetensors
python examples/inference_numpy.py --model blueprint-ai-hq-main/glassnet-d512-ext6-37pct
```

The loader refuses a checkpoint whose vocabulary does not match its `labels.json`, because a silent
mismatch decodes every id to the wrong word. That happened once and is fixed.

## What the accuracy number means

It is next-token accuracy on held-out text: given 32 tokens, how often the correct next token is the
model's top pick. Random guessing over a 12,002-word vocabulary is about 0.008%. It is not
conversational ability, and we do not report it as such.

## Not published here

Training-ladder checkpoints from the data-scale experiments (500k / 2M / 4M / 8M windows) stay local.
Their numbers are in `docs/history/NOGATE-*-RESULT.md`, and the best d256 rung reached 24.51% held-out
at 3,811,534 parameters. They will be uploaded only if a person can do something useful with them.

## The two files in this directory, and what each one can prove

Both files carry their own configuration inside a `__meta__` string: architecture width, patch size or window, seed, and every concept's name and formula. So the
weights are self-describing and nothing in the table below has to be taken on trust.

| file | parameters | what it is |
|---|---|---|
| `readable_image_relu6_s0_ep24.npz` | 15,977 | the readable image model, 21 named concept neurons between the patch front-end and the answer layer, one ReLU added between the patch projection and the concept layer |
| `chat_d256_ours_s0_best.npz` | 2,196,458 | the chat model at width 256 with 26 named concepts, best checkpoint of the seed-0 data-budget arm |

## Re-measured here, not copied from a log

`tools/verify_published_models.py` reads each file, rebuilds the network from the declaration inside the file, loads the weights and measures again. Its output on
2026-12-02:

```
readable_image_relu6_s0_ep24.npz
  parameters in the file: 15977
  declared: width D=56, patch=14, image=28, seed=0, 21 named concepts
  RE-MEASURED on the 10,000-image held-out split: 86.43%
  published figure: 86.43%   difference: -0.00 points

chat_d256_ours_s0_best.npz
  parameters in the file: 2196458
  rebuilt from the declaration alone: 2196458 parameters
  agreement: EXACT
  NOT RE-MEASURED: the training corpus is not published, so the 46.78 percent accuracy cannot be re-derived here.
```

So the image model's published accuracy **is** reproducible from the weights in this repository, on the real held-out split, and the chat file is provably the
architecture it claims to be. What the chat model's 46.78 percent needs is the training corpus, which is not published: that figure is labelled as not re-measured
rather than presented as if the weights alone reproduced it.

Two bugs were found in this verifier while writing it, both in the checker rather than in the files: it first computed the chat parameter count with width instead of
window x width (which reported a false mismatch of 419,328 parameters), and it first rebuilt the image concepts with a support threshold that dropped five of the 21
the run kept. Both are fixed, and the corrected output is the block above.
