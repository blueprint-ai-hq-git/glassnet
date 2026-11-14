"""GlassNet — a fully transparent, from-scratch neural network system.

Everything here is our own code on NumPy: no torch, no keras, no autograd
libraries, no pretrained weights. See README.md for the project rules.
"""

__version__ = "0.1.0"

# ---------------------------------------------------------------- the 5-20 line surface
# This is what "a library where training takes 5-20 lines" means: the current, gated engine behind names a person can
# use without knowing the internals. The older modules in this package are kept as they were.
from .facade import load_chat, model, fit, why, audit, save, load, Dataset, auto_concepts  # noqa: E402,F401

# the readable rule models: load one and ask it why, with MEASURED per-concept attribution
from .rule_explain import load_rules, explain_rules, concept_effects, RuleModel
