# 2026-11-25 - extending the step curve: held-out RISES after ~6,400 steps, and the cause is data exhaustion

Source: lens/runs/STEP-CURVE-LONG.out, lens/runs/STEP-CURVE-LONG.json. Backend: verified cupy path (819 steps/s).

    steps     held-out
     6,400    5.13246
    12,800    6.39181
    25,600    8.61263

## Why this is not the sampler bug again

The earlier collapse (see 2026-11-25-step-curve.md) was my sampler cycling 1,000 windows. That is fixed: this run uses an
epoch shuffle over ALL 20,000 train windows. The rise here is therefore a real property of the setup, and the arithmetic
says what it is:

    25,600 steps x batch 8 = 204,800 draws from 20,000 distinct windows = about 10 passes over the same data.

At ~10 epochs on 20,000 windows the model is fitting the windows, not the task. Held-out loss rising is overfitting under
data exhaustion, which is exactly what the 3-seed distinct-data result predicted from the other direction (more distinct
data helped: -0.0306).

## Conclusion, and it changes the plan

STEPS ARE NOT THE BINDING CONSTRAINT AT THIS DATA VOLUME. The binding constraint is DISTINCT DATA. Feeding 4x the steps
into 20,000 windows makes the model worse. To train longer, the data must grow first, which is why the self-verified
synthetic path (maths and code, labels checkable by execution) is the next real lever rather than a bigger step budget.

## Instrument bug, recorded rather than hidden (ninth)

This run reused exp_step_curve.py's verdict block after I changed CHECKPOINTS to [6400, 12800, 25600]. The gains dict is
keyed by those step counts, but the verdict text reads gains at 1600/3200/6400, so P1/P2 printed with +0.00000 and the
literal verdict line says "the curve stops paying early" using numbers that do not exist in this run. The RAW CURVE above
is correct and is what should be quoted; the P1/P2/P3 lines from this file must not be.
