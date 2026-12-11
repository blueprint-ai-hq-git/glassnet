#!/usr/bin/env python3
"""chat_demo.py - the owner's 4-input test: chat/math + image + video + audio through the X-Ray router.
Image/video/audio inputs are SYNTHETIC npy arrays built right here (documented as such) because the
point is the X-Ray path, not new data. Every reply prints the pre-output X-Ray first."""
import os
import sys

import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJ)

from lens.chat import respond  # noqa: E402

rng = np.random.default_rng(7)
img = np.zeros((28, 28), np.float32)
img[:12, 8:20] = 0.9                                  # bright block, top half, left-right symmetric
f0 = rng.random((28, 28)).astype(np.float32) * 0.3
f2 = np.clip(f0 + (rng.random((28, 28)).astype(np.float32) - 0.5) * 0.6, 0, 1)   # big change -> has_motion
win = -30.0 + rng.standard_normal((50, 65)).astype(np.float32) * 3.0
win[:, :32] += 15.0                                   # low-band heavy -> has_voiced / has_high_energy
win[0] += 10.0                                        # onset at the first column

print("=" * 70 + "\n[1] chat/math: what's 2+2\n" + respond("what's 2+2"))
print("\n" + "=" * 70 + "\n[2] math/big: 7359 + 1648\n" + respond("compute 7359 + 1648"))
print("\n" + "=" * 70 + "\n[3] general: capital of France?\n" + respond("what is the capital of France?"))
print("\n" + "=" * 70 + "\n[4] image (synthetic 28x28)\n" + respond("describe this image", image=img))
print("\n" + "=" * 70 + "\n[5] video (2 frames, big change)\n" + respond("what happens next?", frames=[f0, f2]))
print("\n" + "=" * 70 + "\n[6] audio (synthetic speech-like window)\n" + respond("describe this audio", audio=win))
