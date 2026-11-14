"""glassnet.concept_pool - a wider, de-duplicated candidate pool of measurable pixel concepts.

Why: the original Phase 2 concept set contains near-duplicate NAMES that a human cannot tell apart
(`ink_amount`/`quad_LL_ink` correlate at 0.926, `ink_amount`/`center_ink` at 0.922), and 4-6 of its 14 neurons are better
explained by a different name. This pool adds orthogonal candidates (edge gradients, corner occupancy, stroke-width proxy,
ink entropy, row/column asymmetry, ring occupancy) so a selection pass can choose a set that is both learnable and diverse.

Every feature is computed from the 28x28 pixels with arithmetic a person can redo by hand; each has a plain-English
description in DESC so a report can print what the name means.
"""
import numpy as np

DESC = {
    "ink_amount":        "mean pixel ink over the whole image",
    "ink_entropy":       "entropy of the ink distribution across 4x4 blocks (how spread out the ink is)",
    "symmetry_lr":       "1 - mean |X - fliplr(X)|: mirror symmetry left-right",
    "symmetry_ud":       "1 - mean |X - flipud(X)|: mirror symmetry top-bottom",
    "top_heavy":         "ink in the top half minus ink in the bottom half",
    "left_heavy":        "ink in the left half minus ink in the right half",
    "center_ink":        "ink in the central 12x12 square",
    "ring_ink":          "ink in the 2-pixel border ring",
    "corner_ink":        "ink in the four 6x6 corners",
    "quad_UL_ink":       "ink in the upper-left quadrant",
    "quad_UR_ink":       "ink in the upper-right quadrant",
    "quad_LL_ink":       "ink in the lower-left quadrant",
    "quad_LR_ink":       "ink in the lower-right quadrant",
    "row_ink_std":       "standard deviation of ink per row (how uneven the rows are)",
    "col_ink_std":       "standard deviation of ink per column",
    "grad_x_mean":       "mean |horizontal gradient|: vertical-edge strength",
    "grad_y_mean":       "mean |vertical gradient|: horizontal-edge strength",
    "grad_ratio":        "grad_x_mean / (grad_y_mean + grad_x_mean): which edge direction dominates",
    "stroke_width":      "ink_amount / (edge strength): a proxy for how thick the strokes are",
    "ink_rows_nonzero":  "fraction of rows that contain any ink (how tall the object is)",
    "ink_cols_nonzero":  "fraction of columns that contain any ink (how wide the object is)",
    "aspect":            "ink_rows_nonzero / ink_cols_nonzero: height-to-width ratio",
    "vertical_edges":    "count of strong horizontal transitions (vertical strokes)",
    "horizontal_edges":  "count of strong vertical transitions (horizontal strokes)",
    "bright_core":       "1 - the darkest 2x2 patch: how black the object's darkest part is",
    "edge_balance":      "difference between left and right edge strength",
}


def _blocks(X):
    return X.reshape(-1, 28, 28)


def compute_pool(X_flat):
    """(N, 784) -> (N, 26) raw candidate features, in the key order of NAMES below."""
    X = _blocks(X_flat.astype(np.float32))
    n = len(X)
    out = {}
    out["ink_amount"] = X.mean(axis=(1, 2))
    B = X.reshape(n, 4, 7, 4, 7).mean(axis=(2, 4)).reshape(n, 16)
    p = B / (B.sum(axis=1, keepdims=True) + 1e-8)
    out["ink_entropy"] = -(p * np.log(p + 1e-8)).sum(axis=1)
    out["symmetry_lr"] = 1.0 - np.abs(X - X[:, :, ::-1]).mean(axis=(1, 2))
    out["symmetry_ud"] = 1.0 - np.abs(X - X[:, ::-1, :]).mean(axis=(1, 2))
    out["top_heavy"] = X[:, :14, :].mean(axis=(1, 2)) - X[:, 14:, :].mean(axis=(1, 2))
    out["left_heavy"] = X[:, :, :14].mean(axis=(1, 2)) - X[:, :, 14:].mean(axis=(1, 2))
    out["center_ink"] = X[:, 8:20, 8:20].mean(axis=(1, 2))
    ring = np.zeros((n, 28, 28), dtype=bool)
    ring[:, :2, :] = ring[:, -2:, :] = True
    ring[:, :, :2] = ring[:, :, -2:] = True
    out["ring_ink"] = (X * ring).sum(axis=(1, 2)) / ring.sum(axis=(1, 2))
    corners = np.zeros((n, 28, 28), dtype=bool)
    corners[:, :6, :6] = corners[:, :6, -6:] = True
    corners[:, -6:, :6] = corners[:, -6:, -6:] = True
    out["corner_ink"] = (X * corners).sum(axis=(1, 2)) / corners.sum(axis=(1, 2))
    out["quad_UL_ink"] = X[:, :14, :14].mean(axis=(1, 2))
    out["quad_UR_ink"] = X[:, :14, 14:].mean(axis=(1, 2))
    out["quad_LL_ink"] = X[:, 14:, :14].mean(axis=(1, 2))
    out["quad_LR_ink"] = X[:, 14:, 14:].mean(axis=(1, 2))
    out["row_ink_std"] = X.mean(axis=2).std(axis=1)
    out["col_ink_std"] = X.mean(axis=1).std(axis=1)
    gx = np.abs(np.diff(X, axis=2))
    gy = np.abs(np.diff(X, axis=1))
    out["grad_x_mean"] = gx.mean(axis=(1, 2))
    out["grad_y_mean"] = gy.mean(axis=(1, 2))
    out["grad_ratio"] = out["grad_x_mean"] / (out["grad_y_mean"] + out["grad_x_mean"] + 1e-8)
    out["stroke_width"] = out["ink_amount"] / (out["grad_x_mean"] + out["grad_y_mean"] + 1e-8)
    out["ink_rows_nonzero"] = (X.mean(axis=2) > 0.05).mean(axis=1)
    out["ink_cols_nonzero"] = (X.mean(axis=1) > 0.05).mean(axis=1)
    out["aspect"] = out["ink_rows_nonzero"] / (out["ink_cols_nonzero"] + 1e-8)
    out["vertical_edges"] = (gx > 0.5).mean(axis=(1, 2))
    out["horizontal_edges"] = (gy > 0.5).mean(axis=(1, 2))
    # 28 = 14 x 2, so a 2x2 block grid (a 3x3 tiling does not divide 28)
    out["bright_core"] = 1.0 - X.reshape(n, 14, 2, 14, 2).mean(axis=(2, 4)).min(axis=(1, 2))
    out["edge_balance"] = gx[:, :, :14].mean(axis=(1, 2)) - gx[:, :, 14:].mean(axis=(1, 2))
    names = list(DESC.keys())
    return np.stack([out[k] for k in names], axis=1), names


def normalise(raw, lo=None, hi=None):
    if lo is None:
        lo, hi = raw.min(axis=0), raw.max(axis=0)
    return np.clip((raw - lo) / (hi - lo + 1e-9), 0.0, 1.0).astype(np.float32), lo, hi
