#!/usr/bin/env python3
"""chat.py - the Conversational Multimodal GlassNet (owner's money-plan: one place you can actually talk).

DESIGN (his words, 2026-12-11): full transparency, NOT forced honesty - the model may think something
wrong; what is required is the mathematical X-Ray. So every reply is preceded by a PRE-OUTPUT X-RAY:
  [X-RAY] route: which detector the input was routed to and why
  [X-RAY] path:  the fired concepts with their measured values, or the math chain's named steps
  [X-RAY] predicted direction: what the readout implies BEFORE the sentence is composed
and the final reply is composed by the local conversational backbone (qwen2.5-0.5b GGUF via
llama-server, converted from his own safetensors, nothing downloaded) fed the glass-box readout as
grounded context. The backbone can be wrong about the world; the X-Ray above it shows exactly what
OUR detectors measured, so anyone can check the backbone against the instruments.

TRAINING X-RAY HOOK (his second rule): train_xray() is the one function any trainer calls per epoch to
dump how the model chose its path, how each concept learned, and how it reacted to a batch - to a JSONL
file, not just a loss number. train_audio_v2-style loops call it with (epoch, batch_stats, concept_stats).

MODALITIES: math -> probe/runs/REASONING-CHAIN-pair.npz (the 100% chain);
            image -> the shipped temporal-diff video model's concept detectors (same formulas);
            video (2 frames) -> has_motion etc. + change verdict;
            audio -> the 7 audited concepts of audio_v2.
USAGE:  python3 lens/chat.py "what's 2+2"
        python3 lens/chat.py "capital of France?"
        python3 lens/chat.py --image IMG.npy | --video F0.npy F2.npy | --audio WIN.npy
"""
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # lens/chat.py -> GlassNet root
sys.path.insert(0, PROJ)
sys.path.insert(0, os.path.join(PROJ, "lens", "scripts"))

GGUF = os.path.join(PROJ, "data", "chat", "backbone-q4_k_m.gguf")
PORT = 8901
CHAIN_NPZ = os.path.join(PROJ, "probe", "runs", "REASONING-CHAIN-pair.npz")
BASE = 10
STEPS = 4


# ------------------------------------------------------------------ X-Ray plumbing
def xray(route, path, direction):
    lines = ["[X-RAY] route:    %s" % route,
             "[X-RAY] path:     %s" % path,
             "[X-RAY] predicted direction: %s" % direction]
    print("\n".join(lines))
    return "\n".join(lines)


def train_xray(log_path, epoch, batch_stats, concept_stats):
    """The Training X-Ray hook: per epoch, HOW it learned - not just a loss number.
    batch_stats: dict like {loss, lr, n_seen, reaction: 'text' of a probe batch's concept firing}
    concept_stats: list of {concept, own_auroc, act_mean, act_std, corr_best_other, verdict}"""
    rec = {"epoch": epoch, "ts": time.time(),
           "how_it_chose": batch_stats.get("reaction", ""),
           "batch": {k: v for k, v in batch_stats.items() if k != "reaction"},
           "concepts": concept_stats}
    with open(log_path, "a") as f:
        f.write(json.dumps(rec, default=float) + "\n")


# ------------------------------------------------------------------ backbone (local llama-server)
def _server_up():
    try:
        urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=1)
        return True
    except Exception:
        return False


def ensure_backbone():
    if _server_up():
        return True
    if not os.path.exists(GGUF):
        return False
    subprocess.Popen(["/home/yahya/llama.cpp/build/bin/llama-server",
                      "-m", GGUF, "--port", str(PORT), "-c", "2048", "-t", "2", "--mlock"],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(60):
        time.sleep(1)
        if _server_up():
            return True
    return False


def backbone_reply(user_text, glass_context, max_tokens=160):
    """General knowledge + tone come from the local backbone; OUR instruments' readout is injected as
    grounded context, so the backbone narrates the glass-box result instead of inventing its own."""
    if not ensure_backbone():
        return "(backbone offline - glass-box readout only)"
    msgs = [{"role": "system", "content":
             "You are GlassNet's voice. You are given instrument readouts from transparent detectors; "
             "narrate them plainly and briefly. Never contradict the readout numbers."},
            {"role": "user", "content": (glass_context + "\n\n") + user_text}]
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % PORT,
                                 data=json.dumps({"messages": msgs, "max_tokens": max_tokens,
                                                  "temperature": 0.4}).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        r = json.loads(urllib.request.urlopen(req, timeout=90).read())
        return r["choices"][0]["message"]["content"].strip()
    except Exception as e:
        return "(backbone error: %s - glass-box readout only)" % e


# ------------------------------------------------------------------ math chain (the 100% glass-box chain)
def _chain():
    z = np.load(CHAIN_NPZ)
    return {i: (z["step%d_W" % i], z["step%d_b" % i]) for i in range(STEPS)}, str(z["input_mode"])


def chain_sum(a, b):
    """a, b: int strings up to 4 digits. Returns (answer, human-readable named-step chain)."""
    W, mode = _chain()
    assert mode == "pair"
    ad = [int(c) for c in str(a).zfill(STEPS)][::-1]   # little-endian: step 0 = ones
    bd = [int(c) for c in str(b).zfill(STEPS)][::-1]
    carry, digits, chain = 0, [], []
    for i in range(STEPS):
        x = np.zeros((1, BASE * BASE + 1), np.float32)
        x[0, ad[i] * BASE + bd[i]] = 1.0               # the NAMED pair feature - the whole trick
        x[0, -1] = carry
        tot = int(np.argmax(x @ W[i][0] + W[i][1]))      # the named total 0..19, straight from the checkpoint
        digit, carry_out = tot % BASE, int(tot >= BASE)
        chain.append("step%d: pair(%d,%d)+carry%d -> named total %d -> digit %d, carry %d"
                     % (i, ad[i], bd[i], carry, tot, digit, carry_out))
        digits.append(digit)
        carry = carry_out
    ans = int("".join(map(str, digits[::-1])))
    if carry:
        ans += BASE ** STEPS
    return ans, " | ".join(chain), bool(carry)


MATH_RE = re.compile(r"(\d{1,4})\s*\+\s*(\d{1,4})")


# ------------------------------------------------------------------ perception detectors (formulas ARE glass)
def concept_lines(X, name_val_thr_dir):
    out = []
    for name, val, thr, direction in name_val_thr_dir:
        fires = val > thr if direction > 0 else val < thr
        out.append("%-18s %.4f (threshold %.4f) -> %s" % (name, val, thr, "FIRES" if fires else "quiet"))
    return out


def image_concepts(img):
    """img: (28,28) or (H,W) float array -> the video line's concept measures (frames only, plane 2)."""
    f = np.asarray(img, np.float32)
    lo, hi = f.min(), f.max()
    f = (f - lo) / max(hi - lo, 1e-6)
    e = f.mean()
    ex = np.abs(np.diff(f, axis=1)).mean()
    ey = np.abs(np.diff(f, axis=0)).mean()
    sym = np.abs(f - f[:, ::-1]).mean()
    top = f[: f.shape[0] // 2].mean() - f[f.shape[0] // 2:].mean()
    ctr = f[7:21, 7:21].mean() - f.mean()
    med_thr = {"is_bright": (0.5, +1), "has_vertical_edges": (0.05, +1), "has_horizontal_edges": (0.05, +1),
               "left_right_symmetric": (0.15, -1), "occupies_top": (0.0, +1), "is_centred": (0.0, +1)}
    vals = [("is_bright", e, med_thr["is_bright"][0], 1), ("has_vertical_edges", ex, 0.05, 1),
            ("has_horizontal_edges", ey, 0.05, 1), ("left_right_symmetric", sym, 0.15, -1),
            ("occupies_top", top, 0.0, 1), ("is_centred", ctr, 0.0, 1)]
    return vals


def video_concepts(f0, f2):
    diff = np.abs(f2 - f0).mean()
    d = np.asarray(f2, np.float32) - np.asarray(f0, np.float32)
    vertical = np.abs(np.diff(d, axis=1)).mean()
    horizontal = np.abs(np.diff(d, axis=0)).mean()
    return [("has_motion", diff, 0.02, 1), ("has_vertical_edges", vertical, 0.03, 1),
            ("has_horizontal_edges", horizontal, 0.03, 1)]


def audio_concepts(win):
    """win: (50,65) dB spectrogram window - the 7 audited audio concepts, same formulas as the audit."""
    X = np.asarray(win, np.float32)[None]
    def mm(fn):
        v = fn(X)
        return float(np.asarray(v).ravel()[0])
    vals = [("has_high_band", mm(lambda X: X[:, :, 48:].mean()), 0.0, 1),
            ("is_broadband", mm(lambda X: X.mean(axis=1).std(axis=1)), 3.0, -1),
            ("has_tonal_peak", mm(lambda X: X.mean(axis=1).max(axis=1) - X.mean(axis=1).mean(axis=1)), 5.0, 1),
            ("has_energy_rise", 0.0, 0.0, 1),
            ("has_onset", mm(lambda X: X.mean(axis=2)[:, 0] - X.mean(axis=(1, 2))), 0.0, 1),
            ("has_mid_band", mm(lambda X: X[:, :, 33:48].mean()), 0.0, 1)]
    e = X.mean(axis=2)[0]
    t = np.arange(e.shape[0], dtype=np.float32) - e.shape[0] / 2.0
    rise = float((e * t).mean())
    vals[3] = ("has_energy_rise", rise, 0.0, 1)
    voiced = float((X[:, :, :32].mean() / max(X.mean(), 1e-6)) > 0.75)
    vals.append(("has_voiced", float(X[:, :, :32].mean() / max(X.mean(), 1e-6)), 0.75, 1) if False
                else ("has_voiced", float(X[:, :, :32].mean() - X[:, :, 32:].mean()), 0.0, 1))
    return vals


def _load_npy_or_quit(p):
    a = np.load(p)
    return a


# ------------------------------------------------------------------ router
def respond(user_text, image=None, frames=None, audio=None):
    if image is not None:
        img = np.asarray(image, np.float32)
        vals = image_concepts(img)
        fired = [n for n, v, t, d in vals if (v > t if d > 0 else v < t)]
        x = xray("image -> vision concept detectors (formulas above)",
                 concept_lines(img, [(n, v, t, d) for n, v, t, d in vals]), "concepts fired: %s" % (fired or "none"))
        return x + "\n\n" + backbone_reply(user_text or "describe what you see", x)
    if frames is not None:
        vals = video_concepts(frames[0], frames[-1])
        motion = vals[0][1]
        verdict = "the NEXT frame will change a LOT" if motion > 0.02 else "the NEXT frame will change little"
        x = xray("video (2 frames) -> temporal-diff detectors",
                 concept_lines(None, vals), verdict)
        return x + "\n\n" + backbone_reply(user_text or "describe this video", x)
    if audio is not None:
        vals = audio_concepts(audio)
        fired = [n for n, v, t, d in vals if (v > t if d > 0 else v < t)]
        x = xray("audio window -> 7 audited spectral concepts",
                 concept_lines(None, vals), "concepts fired: %s" % (fired or "none"))
        return x + "\n\n" + backbone_reply(user_text or "describe this audio", x)
    m = MATH_RE.search(user_text or "")
    if m:   # ANY a+b routes through the 100% chain - the backbone never does arithmetic (2+2 included)
        a, b = m.group(1), m.group(2)
        ans, chain, carried = chain_sum(a, b)
        x = xray("math -> glass-box named-step chain (no hidden layer, checkpoint seed 0)",
                 chain, "answer %d, carry-out %s" % (ans, carried))
        return x + "\n\n" + backbone_reply(user_text, x + "\nThe verified arithmetic result is %s + %s = %d." % (a, b, ans))
    x = xray("text -> local conversational backbone (no detector applies)",
             "no glass-box instrument applies to this input", "free-form reply from the backbone")
    return x + "\n\n" + backbone_reply(user_text, "")


def main():
    args = sys.argv[1:]
    img = frames = audio = None
    text = []
    i = 0
    while i < len(args):
        if args[i] == "--image":
            img = _load_npy_or_quit(args[i + 1]); i += 2
        elif args[i] == "--video":
            frames = [_load_npy_or_quit(args[i + 1]), _load_npy_or_quit(args[i + 2])]; i += 3
        elif args[i] == "--audio":
            audio = _load_npy_or_quit(args[i + 1]); i += 2
        else:
            text.append(args[i]); i += 1
    print(respond(" ".join(text), image=img, frames=frames, audio=audio))


if __name__ == "__main__":
    main()
