"""WIDENED CONCEPT SET - keep ALL defined concepts instead of 26, changing nothing else.

WHY. Today's measurements put the readable arm 3.46 points behind a plain control at matched shape, and settled two
things: the concept targets are worth +2.72 of that (real against shuffled labels), and the 26 labels do not co-occur
(pairwise phi mean -0.000, 4 of 325 pairs above 0.10). So the labels are separable and honest, and the remaining cost
must be in the layer: 26 supervised slots is a narrow bottleneck through which the whole answer has to pass.

ONE KNOB. The wide module drops concepts below a support floor of 0.005, keeping 26 of 43 defined. This wrapper keeps
all 43 by lowering the floor, and touches nothing else - same targets, same lam_concept, same architecture, same data.
If the cost is the narrow bottleneck, more slots should recover part of the 3.46; if it does not recover, the bottleneck
is not the count and the next lever is the form of the concept targets themselves.
"""
import chat_concepts_wide as _base

FLOOR = 0.0005


def build(vocab, ids, train_mask, min_support=None, windows=None):
    cs, spec = _base.build(vocab, ids, train_mask, min_support=(FLOOR if min_support is None else min_support), windows=windows)
    print("[wide-all] kept %d of %d defined concepts at floor %.4f" % (len(cs), spec.get("n_defined", "?"), FLOOR))
    return cs, spec
