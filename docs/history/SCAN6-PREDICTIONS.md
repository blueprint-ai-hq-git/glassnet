# State core run 6: does input sensitivity grow with training? Predictions BEFORE the run

Run 5 measured: output distribution KL across six different words 0.0102 nats; capacity ruled out (d512
probe 0.0108); bias ruled out (33x smaller than the input term, KL unchanged without it); mechanism is a
projection collapse (logit cosine 0.88). So the remaining suspect is TRAINING LENGTH on the readout.

One knob against run 5: steps 1500 -> 6000 (batch 32, same data, same radius 0.9, same clipping, same lr
schedule shape).

- K1: input sensitivity rises - KL across the six prefix-free words above **0.05** nats by step 6000.
  Falsified if it stays at or below 0.05, which would mean training length is not the limit either and the
  state needs input forced in every step.
- K2: held-out accuracy above run 5's **5.34%**.
- K3: state cosine stays below 0.9 (the fix keeps holding across a longer run).
No claim about speech until K1 holds.
