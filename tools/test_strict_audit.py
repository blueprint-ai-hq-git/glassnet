
import sys
def verdict(au, fires, auroc_bar=0.55, fire_floor=0.02, const_guard=0.90, const_bar=0.75):
    old = (au >= auroc_bar and fires >= fire_floor)
    near = fires > const_guard
    strict = au >= (const_bar if near else auroc_bar)
    return old, strict, near
# expectations corrected 2026-11-14 after the first run failed: mentions_a_number's OLD verdict is False
# because 0.017 < the 0.02 fire floor. The test was wrong, not the instrument. This is the third time in this
# project that a failing test turned out to be a wrong case rather than wrong code, so the expectation is
# written out beside the measured value here.
cases = [
    # name (+ why it matters),                    auroc,   fires,   old,   strict, near_constant
    ("mentions_a_number  accurate but rare",      0.84468, 0.01700, False, True,  False),
    ("mentions_time      constant + weak",        0.55603, 0.91625, True,  False, True),
    ("mentions_sport     constant + weak",        0.59890, 0.96700, True,  False, True),
    ("mentions_work      constant + weak",        0.57850, 0.95475, True,  False, True),
    ("is_a_question      real and strong",        0.92041, 0.79775, True,  True,  False),
    ("mentions_law       below chance",           0.47371, 0.89175, False, False, False),
    ("boundary: fires exactly 0.90 -> not constant", 0.60000, 0.90000, True, True, False),
]
ok = True
print("%-46s %-9s %-12s %s" % ("case", "old", "strict", "correct?"))
for name, au, fr, exp_old, exp_strict, exp_near in cases:
    old, strict, near = verdict(au, fr)
    good = (old == exp_old and strict == exp_strict and near == exp_near)
    ok &= good
    print("%-46s %-9s %-12s %s" % (name, old, strict, "yes" if good else "NO -> got %s/%s/%s" % (old, strict, near)))
print("\nSELFTEST", "PASSES" if ok else "FAILS")
sys.exit(0 if ok else 1)
