# FULL TASK BOARD - every item Yahya has asked for, with its real state
# Counted 2026-11-11 16:20. Nothing is dropped; nothing is marked done without a measured number.

## A. THE ORIGINAL GLASSNET PROJECT (5 parts from the first brief)
A1. From-scratch engine (own tensors, autograd, layers, losses, SGD)      -> BUILT, gradient-checked (1.9e-10)
A2. Readable architecture (named concepts, sparse rules, answer layer)    -> BUILT, 36 concepts, label audit exists
A3. Auto-pilot trainer that needs no settings typed in                    -> PARTIAL (queue + arms scripted, not one-touch)
A4. Data judge model that scores data good/bad                            -> NOT BUILT (designed only)
A5. 5-20 line library with explain()                                      -> PARTIAL (api.py + explain exist, not 5-line clean)

## B. THE GOALS YOU SET LATER (each with its measured state today)
B1. Beat normal models at matched size, every benchmark                   -> OPEN; first honest benchmark built: 0.0% on 6 tasks
B2. Unlimited context                                                     -> OPEN (current window 32 tokens)
B3. Our own KV cache                                                      -> NOT BUILT
B4. Our own optimiser wired in                                            -> BUILT; measured: +3.16 pp at 500k steps, -0.29..-1.54 later
B5. Our own combined training method, settings found on it                -> IN PROGRESS: RL ladder done, anchored arm done
B6. Own RL + dictionary + the whole idea                                  -> RL: does NOT beat supervised yet (24.50 vs 24.17)
B7. Dictionary / full vocabulary (no word cap)                            -> DECIDED: keep words; cap is real (unk top-1 13.73%)
B8. Model must compute numbers, not memorise words                        -> NOT BUILT (numeric head exists, unmeasured end to end)
B9. Standard tags + thinking block                                        -> tags done (ChatML), thinking block NOT BUILT
B10. Per-word state for consistency                                       -> NOT BUILT
B11. Live browser inspector                                               -> RUNNING (glassnet-liveview.service active)
B12. One-switch stop/start that loses nothing                             -> BUILT (STOP-NIGHT + systemd units + checkpoints)
B13. Supply-chain-style behavioural self-check                            -> PARTIAL (check_pii, pii_audit; model self-check absent)
B14. 10B-on-disk execution                                                -> NOT BUILT
B15. Copying unseen words (the capability blocking arithmetic)            -> POINTER WORKS ALOONE (58-63%); mixed model loses the VOTE
B16. Readability that does not cost accuracy                              -> OPEN; readable-only costs 5.22 pp

## C. NEW TASK TODAY - Android app (OnePlus 9 Pro, LineageOS, Android 17)
C1. Install a build toolchain that needs no Gradle and no sudo          -> SDK downloading now in background
C2. App lists ALL cells at the location: PCI/CI, band, RSRP/RSRQ/SINR   -> building
C3. App measures real throughput per cell and ranks towers by speed     -> building (empirical, attributed to serving cell)
C4. App lets you pick / prefer the fastest, band-lock where root allows -> building with honest limits (see note)
C5. Works on mobile data only, no server, nothing sent anywhere          -> by design, all local

## D. THE RULE I BROKE AND AM FIXING
D1. Do not focus on one thread and leave others for a week. Run parallel workstreams.
D2. Keep the GPU busy with the next arm while building the app.
