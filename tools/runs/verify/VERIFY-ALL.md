# VERIFY-ALL — full-project fresh run (2026-11-20 10:45)

Every step below ran at FULL settings (same commands as the phase gates), every log is in runs/verify/. Headline numbers below are read back from the FRESH run's own artifacts.

| step | result | seconds |
|---|---|--:|
| gate1 gradcheck | FAIL ✘ | 0 |
| library tests | FAIL ✘ | 0 |
| P1 xor gate | FAIL ✘ | 0 |
| P1 baseline | FAIL ✘ | 0 |
| P2 train (full) | FAIL ✘ | 0 |
| P2 audit | FAIL ✘ | 0 |
| P2 explain | FAIL ✘ | 0 |
| P2 ablations | FAIL ✘ | 0 |
| P3 auto-pilot | FAIL ✘ | 0 |
| P3 controls | FAIL ✘ | 0 |
| P4 judge | FAIL ✘ | 0 |
| P5 20-line gate | FAIL ✘ | 0 |
| P6 fair fight | FAIL ✘ | 0 |

steps: 0/13 passed · total 0s

## Artifacts
- missing: ['LICENSE', 'README.md', 'PHASES.md', 'PROBLEMS.md', 'CONCEPTS.md', 'DATA_LICENSES.md', 'HIDDEN_DEFAULTS.md', 'docs/BEGINNER.md', 'pyproject.toml', 'examples/example_20_lines.py', 'examples/example_evo_switch.py', 'runs/phase1/BASELINE.md', 'runs/phase1/baseline_summary.json', 'runs/phase2/PHASE2-BASELINE.md', 'runs/phase2/audit.md', 'runs/phase2/ablations.md', 'runs/phase3/PHASE3-REPORT.md', 'runs/phase3/CONTROLS.md', 'runs/phase4/PHASE4-REPORT.md', 'runs/phase4/mistakes.png', 'runs/phase4/summary.json', 'runs/phase5/PHASE5-REPORT.md', 'runs/phase5/gate_20lines.log', 'runs/phase6/PHASE6-REPORT.md', 'runs/phase6/summary.json', 'runs/phase2/explain/*.png', 'runs/phase5/report_*.png', 'runs/phase6/evo_seed*.npz']

## Headline numbers (fresh run)
```
P1 baseline: unreadable ([Errno 2] No such file or directory: '/run/media/yahya/HARD DISK 4/GlassNet/tools/runs/phase1/baseline_summary.json')
P2 readable: unreadable ([Errno 2] No such file or directory: '/run/media/yahya/HARD DISK 4/GlassNet/tools/runs/phase2/final_seed0.json')
P3 auto-pilot: unreadable ([Errno 2] No such file or directory: '/run/media/yahya/HARD DISK 4/GlassNet/tools/runs/phase3/eval_seed0.json')
P4 judge: unreadable ([Errno 2] No such file or directory: '/run/media/yahya/HARD DISK 4/GlassNet/tools/runs/phase4/summary.json')
P6: unreadable ([Errno 2] No such file or directory: '/run/media/yahya/HARD DISK 4/GlassNet/tools/runs/phase6/summary.json')
```

