---
license: mit
library_name: numpy
tags:
- glassnet
- from-scratch
- recurrent
- numpy
- safetensors
- interpretability
language:
- en
---

# glassnet-scan-r9-recurrent

A from-scratch recurrent language model. **Experimental: it cannot hold a conversation.**

## Measured numbers

| metric | value |
|---|---|
| held-out next-token accuracy (teacher-forced) | 16.27% |
| free-running accuracy (fed its own output) | 5.00% |
| free-running repetition | 0.915 |
| state movement from a token 16 steps back | 0.88% |
| parameters | 4735970 |
| effective context (measured) | 2 tokens |
| weights sha256 (canonical: name+dtype+shape+bytes, sorted) | `6dce6567eefa0c6b386fa97101834fb86aa5ebef26631dfd98f34ceeab9aacc4` |
| container file sha256 (this exact file; may differ on rebuild) | `c7e80b9473711e1394185ff2fbbf0e43d526429312d3fd0f7635989c9c8b4ec4` |

Teacher-forced accuracy and free-running accuracy are different measurements and the second one is the honest one: it is what the model does when it has to consume
its own output.

## Files

`model.safetensors` (float32), `config.json`, `MANIFEST.json`.

Source log: `lens/runs/EVAL-R10.txt`.
