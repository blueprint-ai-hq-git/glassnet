# Removing the frequency prior does not help: the readout is genuinely input-flat (2026-11-09)

Hypothesis after run 5: the output ignores the input because the readout has learned the frequency prior,
so subtracting log token frequency at decode should reveal the input signal underneath.

Method: token frequencies measured from a 20,000,000-token slice of the real corpus, log-frequency
subtracted from the logits at decode. Same checkpoint (`scan5_ep1500.npz`), same six prefix-free words.

```
KL across words, log-freq as modelled : max 0.0102 nats
KL across words, log-freq REMOVED    : max 0.0104 nats      <- unchanged
greedy with prior removed:
   hello   -> quesion yoojung yoojung yoojung yoojung ...
   quantum -> yoojung yoojung yoojung yoojung ...
   sad     -> yoojung yoojung yoojung yoojung ...
   france  -> yoojung yoojung yoojung yoojung ...
```

## What this rules out
The frequency prior is NOT what makes the output input-insensitive. Removing it changes KL by 0.0002 nats
and just swaps one degenerate loop ("the , . the , .") for another ("yoojung yoojung ..."), because a rare
token then dominates instead. That is a decoy, not the cause.

## Where that leaves the state core
Four candidate causes have now been eliminated by measurement:
1. recurrent instability - fixed (radius 0.9), and it doubled held-out accuracy 2.34% -> 5.34%
2. capacity - ruled out, d512 probe moved KL 0.0102 -> 0.0108
3. output bias - ruled out, contributes 1/33 of the logit term, KL identical without it
4. frequency prior - ruled out here, KL identical with it subtracted

So the remaining gap is structural: the recurrent state carries input differences that are real but tiny
relative to the state norm, and the readout cannot amplify 0.01 nats of signal into different words. The
shipped d512 model (37.37%) does not rely on the recurrent state alone - it has a DIRECT input-to-output
path (its tied `dmix` readout). The next test is therefore to give this core a direct path from the token
embeddings to the logits, so input sensitivity does not have to survive the whole recurrent loop.
