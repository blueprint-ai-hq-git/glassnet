"""Ask the model which of its own names are true.

Every other example shows what the model can DO. This one shows what it can be trusted to SAY about itself, which for a readable model
is the more important question: a confident explanation attached to a name the network does not honour is worse than no explanation,
because it misleads the reader.

WHAT IT PRINTS
    the held-out accuracy,
    then, for each of the 14 concept neurons, either that it is honest or which other concept it actually tracks,
    with two counts at the end, because two honest questions get different answers:
        marginal     does this neuron predict its own concept better than any other?
        conditional  does it still, once the other concepts are held fixed?

Run:  python3 examples/example_honesty.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from glassnet.api import GlassNet  # noqa: E402

model = GlassNet("fashion-mnist")
model.train(silent=True)

print("\nheld-out accuracy: %.2f%%" % (model.accuracy() * 100))
print()
report = model.honesty(verbose=True)
print()
print("read that as: %d of %d names are true in the easy sense, %d of %d once you control for the other concepts."
      % (report["marginal_honest"], report["k"], report["conditional_honest"], report["k"]))
print("If those two numbers differ, the difference is the part of the explanation you should not trust.")
