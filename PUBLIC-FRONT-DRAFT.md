# DRAFT front page for the public repo - NOT PUBLISHED. Awaiting Yahya's word.

## The one number
Readability costs **3.46 points**. Three seeds, every concept honest:
  55.49 / 55.33 / 55.86  -> 55.56% +-0.27   vs plain control 59.02% +-0.57
  26 of 26 concept neurons mean what their labels say, in all three seeds.

## What that sentence means
Same architecture, same data, same 30 epochs. The only difference is one dial: how hard the 26 middle
neurons are pushed to match human-readable labels. At 0.3 (loose) you get 59.02% and one concept lies.
At 0.6 (full) you get 55.56% and every concept is honest. At 1.0 the price doubles to 7.19 and buys
nothing more - so the price is a dial, not a law.

## The proof it is really open, not just summarised
Image model, 87.41% test. One Fashion-MNIST image, traced end to end:
  class Trouser, probability 0.996868
  concepts fired: top_bottom_symmetric +1.626609, has_diagonal_structure +1.589761, is_thin_structure +1.351440
  sum 7.788587 + bias 0.121423 = logit 7.910010, residual 8.882e-16
  traced down to a single pixel: (18,12) value 0.9608, contribution -0.266176
Cross-checked against the model's own forward pass: 8.750e-07 on logits.

## Where the numbers live
Every figure on this page is re-computed by tools/verify_headline.py: 17 checked, 0 mismatched.
Run files, checkpoints and the audit tool are all in the repository.

## What is measured vs what is aimed
Measured: image 87.41%, audio 97.42%, readable text 55.56% (3 seeds), concept audit 26/26, X-ray residual 8.882e-16.
Aim, not done: equal capability to a plain model of matched size on text; 250K context; live inspector.
Nothing here claims to beat models it has not been measured against.

## Honesty footer
85 citations in this repository point at files a reader cannot open; 76 of those artefacts no longer
exist anywhere. docs/CITATION-AUDIT.md lists every one. A number cited to a missing file is
unverifiable now, not necessarily wrong - and this page says which is which.
