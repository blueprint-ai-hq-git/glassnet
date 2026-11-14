# PHASE 2 — ablations (remove a layer, show what changes)

same schedule everywhere: 10 epochs, batch 128, lr 0.1, seeds [0, 1, 2]

| variant | test acc (post-prune) mean±std | concept AUROC mean±std | avg conns/rule |
|---|---:|---:|---:|
| A0 full (supervisor+L1+prune) | 79.04% ± 1.97% | 79.75% ± 1.61% | 3.00 |
| A1 no concept supervision | 77.80% ± 1.41% | 48.61% ± 3.63% | 3.00 |
| A2 no sparsity (no L1, no prune) | 81.71% ± 0.76% | 77.36% ± 1.01% | 14.00 |
| A3 no rule layer | 83.13% ± 0.42% | 72.26% ± 1.89% | - |

A4 (prune impact) is inside the A0 numbers: acc_pre vs acc_post printed below.

A0 pre vs post prune (per seed):
  seed 0: 80.73% -> 80.75% (+0.02 pts)
  seed 1: 80.46% -> 80.10% (-0.36 pts)
  seed 2: 77.30% -> 76.28% (-1.02 pts)

