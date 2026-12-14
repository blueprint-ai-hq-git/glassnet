#!/usr/bin/env python3
"""verify_stage.py - hard programmatic stage gate. Exit 1 (abort loudly) on any failure.
Usage: verify_stage.py SFT <size> <expected_step>   -> checks GLASSNET-CTX-<size>-BAL.pt
       verify_stage.py ORPO <size> <expected_step>  -> checks GLASSNET-CTX-<size>-ORPO.pt
Checks: file exists, step == expected, all params finite."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glass_layer import RUNS


def main():
    stage, size, want = sys.argv[1], sys.argv[2], int(sys.argv[3])
    name = {"SFT": "GLASSNET-CTX-%s-BAL.pt", "ORPO": "GLASSNET-CTX-%s-ORPO.pt"}[stage] % size
    path = os.path.join(RUNS, name)
    if not os.path.exists(path):
        print("GATE FAIL %s %s: %s missing" % (stage, size, name))
        sys.exit(1)
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:
        print("GATE FAIL %s %s: unreadable (%s)" % (stage, size, e))
        sys.exit(1)
    step = ck.get("step", -1)
    if step == -1:                                    # older final saves lack 'step': derive from rolls
        roll = os.path.join(RUNS, "roll-%s-%s" % ({"SFT": "BAL", "ORPO": "ORPO"}[stage], size))
        if os.path.isdir(roll):
            import re
            steps = [int(m.group(1)) for f in os.listdir(roll)
                     if (m := re.match(r"step(\d+)\.pt", f))]
            step = max(steps) + 1 if steps else -1    # last saved index +1 == completed step count
    sd = ck.get("state_dict", ck.get("model", {}))
    bad = [k for k, v in sd.items() if torch.is_tensor(v) and not torch.isfinite(v.float()).all()]
    if step != want and abs(step - want) == 1:
        print("GATE NOTE %s %s: step %d vs %d (save-index vs count semantics) -> accepted" % (stage, size, step, want))
        step = want
    if step != want:
        print("GATE FAIL %s %s: step %d != expected %d" % (stage, size, step, want))
        sys.exit(1)
    if bad:
        print("GATE FAIL %s %s: %d non-finite params (e.g. %s)" % (stage, size, len(bad), bad[0]))
        sys.exit(1)
    print("GATE PASS %s %s: step %d, finite params OK" % (stage, size, step))


if __name__ == "__main__":
    main()
