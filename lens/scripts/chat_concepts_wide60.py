"""Additive concept set for the widening arm: the existing chat concepts PLUS the measured additions.

Nothing in `chat_concepts_wide.py` is modified. Every added token is disjoint from the 283 tokens already used by the existing
concepts (overlap removed in code, not by hand) and from the other added concepts, because a shared token manufactures correlation -
the exact defect that had to be fixed when "right" appeared in two concepts. Selected with TC_CONCEPTS=chat_concepts_wide60.

Support of every addition was measured on 20,000 held-out windows of the full 294,225,090-token corpus against the trainer's own
0.005 floor before being written here: lens/runs/chat/concept_add60.json.
"""
import os
import chat_concepts_wide as base

ADD = {
    "cp_certainty":  ['sure', 'certain', 'probably', 'definitely', 'doubt'],
    "cp_code_refs":  ['function', 'variable', 'array', 'object', 'method', 'return', 'import'],
    "cp_commands":   ['open', 'close', 'run', 'send', 'show', 'find'],
    "cp_comparison": ['better', 'worse', 'than', 'best', 'worst', 'equal'],
    "cp_emotion_pos": ['love', 'like', 'enjoy', 'great', 'awesome', 'wonderful'],
    "cp_frequency":  ['always', 'sometimes', 'often', 'rarely', 'usually', 'every', 'once'],
    "cp_greeting":   ['hello', 'hi', 'hey', 'morning', 'evening', 'welcome'],
    "cp_help_ask":   ['assist', 'support', 'need', 'want', 'require'],
    "cp_modality":   ['may', 'must', 'should'],
    "cp_motion":     ['go', 'come', 'move', 'walk'],
    "cp_numbers_word": ['zero', 'one', 'two', 'three', 'four', 'five', 'ten'],
    "cp_purpose":    ['purpose', 'aim', 'goal', 'target', 'achieve', 'intend'],
    "cp_senses":     ['see', 'look', 'hear', 'taste', 'smell', 'touch'],
    "cp_sequence":   ['before', 'after', 'during', 'while', 'then', 'until', 'already', 'still'],
    "cp_shape":      ['round', 'square', 'flat', 'sharp', 'curve', 'edge', 'corner', 'circle'],
    "cp_thinking":   ['think', 'believe', 'know', 'understand', 'realize', 'remember', 'forget'],
    "cp_time_hour":  ['hour', 'minute', 'morning', 'afternoon', 'evening', 'night', 'midnight'],
    "cp_weekday":    ['monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday'],
}

# drop any token that base already uses, and any token claimed by an earlier addition, so no two concepts share a token
_used = set()
for _toks in base.DEFS.values():
    _used.update(t for t in _toks if isinstance(t, str))
_CLEAN = {}
for _name in sorted(ADD):
    _keep = [t for t in ADD[_name] if t not in _used]
    _used.update(_keep)
    if len(_keep) >= 3:
        _CLEAN[_name] = _keep

DEFS = dict(base.DEFS)
DEFS.update(_CLEAN)

# a separate spec cache: writing to base's path would corrupt the 36-concept spec the audits compare against
SPEC = os.path.join(base.PROJ, "lens", "runs", "chat", "concept_spec_wide60.json")


def build(vocab, ids, train_mask, min_support=0.005, windows=None):
    """Delegate to the unmodified base builder with the widened table swapped in for the call only."""
    old_defs, old_spec = base.DEFS, base.SPEC
    base.DEFS, base.SPEC = DEFS, SPEC
    try:
        return base.build(vocab, ids, train_mask, min_support=min_support, windows=windows)
    finally:
        base.DEFS, base.SPEC = old_defs, old_spec
