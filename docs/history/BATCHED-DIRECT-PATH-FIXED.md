# Batched direct-path gradients: two real bugs found by the gate, both fixed (2026-11-09)

The batched direct-path step failed its finite-difference check. Diagnosis narrowed it to `emb`
(BATCHED-GRAD-DIAGNOSIS.md) and proved it was a real error, not noise (BATCHED-GRAD-EVIDENCE.md).
Two independent bugs followed from that.

## Bug 1 - contracted the wrong axis of Wd (my index error)
```
pre[t,e] = sum_d xs[t,d] * Wd[d,e]      so      dxs[t,d] = sum_e dpre[t,e] * Wd[d,e]
```
The code said `einsum("btd,de->bte", dpre, Wd)` - one letter swapped, which applies Wd as if `dpre`
were `xs`. Every embedding gradient was therefore wrong while Wx/Wd/Wh/Wa/ba stayed correct, exactly the
pattern the per-parameter diagnostic showed. Correct form: `einsum("bte,de->btd", dpre, Wd)`.

## Bug 2 - scoring positions whose target is <unk>, while <unk> is banned as a prediction
`<unk>` is masked out of the logits, so a position whose TARGET is `<unk>` is unlearnable. Scoring it
anyway made the analytic gradient disagree with finite differences on some seeds: the mask makes the
numeric slope zero (perturbing the banned logit changes nothing) while the one-hot term still injects a
gradient. That is why the gate passed on seeds 5 and 11 and failed on 23 (0.4987 at b[0]) and 41
(0.2500 at ba[0]) - a seed-dependent failure that looked like a formula error and was a scoring error.

Fix: weight such positions to zero instead of scoring them. It is also the correct training behaviour -
never ask the model to predict a token you have cut out of its outputs.

## Gate after both fixes, four independent seeds
```
seed  5: worst 1.684e-10 -> PASS
seed 11: worst 1.595e-10 -> PASS
seed 23: worst 2.648e-10 -> PASS
seed 41: worst 2.700e-10 -> PASS
```

The batched direct-path core is now verified AND fast (792 scored tokens/s against 99 for the
single-chunk version), so run 7 can use it.

## Worth recording
Four times today a check has caught something that would otherwise have entered a training curve
invisibly: the mixed-log METHOD line, the vacuous provenance pass, the saturation making the model
input-blind, and now two gradient bugs. The gate is doing the work it was built for.
