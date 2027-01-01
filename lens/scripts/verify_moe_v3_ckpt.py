#!/usr/bin/env python3
"""Read-only integrity check of a MOE-V3 resident checkpoint (.pt).

Loads the file on CPU with the SAME loader flags the trainer uses
(torch.load(..., map_location="cpu", weights_only=False)) and reports the
metadata the trainer will act on (format, cfg, step, best_val, tok_seen, lr)
plus a dtype / nan / inf sweep over every tensor.

WHY: best.pt is written by atomic_torch_save (tmp + os.replace).  That protects
against a short write but says nothing about whether the file is loadable or
self-consistent.  The end-of-arm report and any continuation arm consume this
file, so it is checked here before they read it.  Nothing is written to the
checkpoint directory; no GPU is touched.

Usage: verify_moe_v3_ckpt.py <path.pt> [<path2.pt> ...]
Exit 0 if every file loads and passes the checks, 1 otherwise.
"""
import sys
import os
import math
import torch

BAD_DTYPES = {torch.bfloat16}


def check(path):
    st = os.stat(path)
    print("=" * 70)
    print("FILE %s" % path)
    print("  size_bytes %d  mtime %s" % (
        st.st_size, __import__("time").strftime("%Y-%m-%d %H:%M:%S", __import__("time").localtime(st.st_mtime))))
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict):
        print("  FAIL: top-level object is %s, expected dict" % type(ck).__name__)
        return False
    ok = True
    print("  format     %s" % ck.get("format"))
    print("  step       %s" % ck.get("step"))
    print("  best_val   %s" % ck.get("best_val"))
    print("  tok_seen   %s" % ck.get("tok_seen"))
    print("  seed       %s" % ck.get("seed"))
    print("  n_params   %s" % ck.get("n_params"))
    print("  opt_name   %s" % ck.get("opt_name"))
    opt = ck.get("opt")
    if isinstance(opt, dict) and "lr" in opt:
        print("  opt_lr     %s" % opt["lr"])
    print("  cfg        %s" % ck.get("cfg"))
    bv = ck.get("best_val")
    if not (isinstance(bv, float) and (math.isfinite(bv) or bv == float("inf"))):
        print("  FAIL: best_val is not a finite float or +inf: %r" % (bv,))
        ok = False
    sd = ck.get("state_dict")
    if not isinstance(sd, dict) or not sd:
        print("  FAIL: state_dict missing or empty")
        return False
    n_t = 0
    n_bad_dtype = 0
    n_nonfinite = 0
    n_numel = 0
    bytes_total = 0
    for k, v in sd.items():
        if not torch.is_tensor(v):
            n_t += 1
            continue
        n_t += 1
        n_numel += v.numel()
        bytes_total += v.numel() * v.element_size()
        if v.dtype in BAD_DTYPES:
            n_bad_dtype += 1
            print("  FAIL: bfloat16 tensor %s (law violation)" % k)
            ok = False
        if v.is_floating_point():
            bad = int((~torch.isfinite(v)).sum().item())
            if bad:
                n_nonfinite += bad
                print("  FAIL: %s has %d non-finite values" % (k, bad))
                ok = False
    print("  tensors    %d  numel %d  payload_bytes %d (%.3f GiB)" % (
        n_t, n_numel, bytes_total, bytes_total / (1024.0 ** 3)))
    print("  bfloat16   %d   non_finite_values %d" % (n_bad_dtype, n_nonfinite))
    rng = ck.get("rng")
    print("  rng_keys   %s" % (sorted(rng.keys()) if isinstance(rng, dict) else None))
    print("  VERDICT    %s" % ("PASS" if ok else "FAIL"))
    del ck
    return ok


def main():
    if len(sys.argv) < 2:
        print("usage: verify_moe_v3_ckpt.py <path.pt> [...]")
        return 2
    all_ok = True
    for p in sys.argv[1:]:
        if not os.path.exists(p):
            print("MISSING %s" % p)
            all_ok = False
            continue
        try:
            all_ok = check(p) and all_ok
        except Exception as e:  # noqa: BLE001
            print("  FAIL: load/scan raised %s: %s" % (type(e).__name__, e))
            all_ok = False
    print("=" * 70)
    print("OVERALL %s" % ("PASS" if all_ok else "FAIL"))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
