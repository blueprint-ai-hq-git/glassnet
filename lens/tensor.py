"""lens/tensor.py — our own tensors and our own autograd.

DESIGN CHOICE THAT FIXES THE OLD ENGINE'S BUG
---------------------------------------------
The previous engine gave every op a `backward` CLOSURE that captured the output tensor. That
creates a reference cycle: output -> closure -> output. Python needs the cycle collector to
reclaim it, and in a long training run that leak is real.

This engine has no closures at all. Each tensor records only:
    _parents : the input tensors (a tuple)
    _op      : a string naming the operation
    _saved   : the small data the backward needs (e.g. the sigmoid output)
and backward is dispatched through OP_BACKWARD[op](out, parents, saved, grad), where the
gradient is PASSED IN as an argument. Nothing captures anything, so nothing cycles. The graph
is released the moment the output is.

BROADCASTING
------------
Deliberately minimal. Only two shapes are allowed: identical shapes, and (N, M) + (M,) which is
the bias add. Anything else raises with both shapes in the message. This removes an entire class
of silent shape bugs at the cost of not supporting a general broadcast engine we do not need.

NUMERICS
--------
float32 by default, matching the kernels. The gradient gate runs in float64 so central
differences are meaningful, and Tensor accepts whatever dtype it is handed.

CORRECTION (2026-10-10): the sentence above was FALSE until today. The constructor cast EVERY
input to float32 unconditionally, so `gradcheck_vision.py` -- which builds float64 tensors and
compares against central differences with a 1e-6 bar -- could never pass: eps=1e-6 is below the
float32 resolution of the accumulated sums, so the "numeric" gradient came back quantised in steps
of 2^-22/(2*eps) = 0.119 and differed from the analytic gradient by up to 1.0. The engine's
gradients were correct all along; the verification was impossible. `set_dtype("float64")` now makes
the docstring true: float32 stays the training default (so nothing about training changes), and the
gradient gate can run in genuine float64.
"""
import numpy as np

from lens import _capi as C
from lens import backend

OPS = {}

# The working dtype. None means "the backend's default" (float32), which is what training uses.
# set_dtype("float64") switches the whole engine for the duration of a gradient check, then
# set_dtype(None) restores float32. Never leave it in float64 for training: the C kernels are
# float32 and float64 doubles memory traffic for no accuracy we need.
_DTYPE = None


def set_dtype(dtype):
    """Select the working dtype for tensors built from here on. None = backend default (float32)."""
    global _DTYPE
    _DTYPE = None if dtype is None else np.dtype(dtype)
    return current_dtype()


def current_dtype():
    """The dtype new tensors will use: the override if set, else the backend default (float32)."""
    return backend.xp.float32 if _DTYPE is None else _DTYPE

# ---------------------------------------------------------------- device
# "cpu" runs everything on our C kernels. "gpu" sends the COMPUTE-BOUND ops (matmul,
# matmul_abt, fused softmax+CE) to our CUDA kernels and leaves the elementwise ops on the CPU.
#
# Why not everything: an elementwise add is memory-bound. Shipping 1 MB to the card and back
# costs more time than the add itself takes on the CPU, so a "fully GPU" version of those ops
# would be SLOWER. The two matmuls and the fused loss are where the FLOPs are -- that is the
# ~90% -- so those are what move. This is stated rather than glossed: elementwise is on the CPU.
DEVICE = "cpu"


def set_device(name):
    """Switch the array module. 'cpu' = NumPy, 'gpu' = CuPy (arrays stay on the card).

    Kept as a thin wrapper over `lens.backend` so existing callers keep working. The old version
    of this function dispatched individual ops to hand-written CUDA kernels while the arrays
    stayed on the host -- which measured 0.69x, SLOWER than the CPU, because every op paid a
    transfer. The device now follows the array, not the op.
    """
    if name not in ("cpu", "gpu"):
        raise ValueError(f"device must be 'cpu' or 'gpu', got {name!r}")
    backend.use_gpu(name == "gpu")
    return backend.device()


def device():
    return backend.device()


def register(name):
    def deco(fn):
        OPS[name] = fn
        return fn
    return deco


class Tensor:
    __slots__ = ("data", "grad", "requires_grad", "name", "_parents", "_op", "_saved")

    def __init__(self, data, requires_grad=False, name=None, _parents=(), _op=None, _saved=None):
        # Duck-typed rather than isinstance-checked: the array module can be numpy or cupy, and
        # `backend.xp` is a module, not a type. Anything with a dtype is already an array.
        target = current_dtype()
        if not hasattr(data, "dtype"):
            data = backend.xp.asarray(data, dtype=target)
        if data.dtype != target:
            data = data.astype(target)
        # Place it on whichever device the backend is using. Without this the parameters stay
        # host arrays after set_device("gpu") and the first cupy op fails with the confusing
        # "Unsupported type <class 'numpy.ndarray'>" -- which is exactly what happened when the
        # device switch was first wired up.
        self.data = backend.to_dev(data)
        self.grad = None
        self.requires_grad = bool(requires_grad)
        self.name = name
        self._parents = _parents
        self._op = _op
        self._saved = _saved

    # ---------------------------------------------------------------- introspection
    @property
    def shape(self):
        return self.data.shape

    @property
    def size(self):
        return self.data.size

    def __repr__(self):
        return (f"Tensor(shape={self.shape}, name={self.name!r}, "
                f"grad={'yes' if self.grad is not None else 'no'})")

    # ---------------------------------------------------------------- backward
    def backward(self):
        """Reverse-mode over the recorded graph. Iterative, no recursion limit issues."""
        topo, seen = [], set()
        stack = [(self, False)]
        while stack:
            node, processed = stack.pop()
            if processed:
                topo.append(node)
                continue
            if id(node) in seen:
                continue
            seen.add(id(node))
            stack.append((node, True))
            for p in node._parents:
                if id(p) not in seen:
                    stack.append((p, False))

        self.grad = backend.xp.ones_like(self.data)
        for node in reversed(topo):
            if node._op is None or node.grad is None:
                continue
            OPS[node._op](node, node._parents, node._saved, node.grad)

    def zero_grad(self):
        self.grad = None


def _accumulate(t, g):
    """Add a gradient into a tensor, creating it on first use. Never in-place on t.grad."""
    if not t.requires_grad or g is None:
        return
    t.grad = g if t.grad is None else t.grad + g


def _unbroadcast(g, shape):
    """Undo a bias-style broadcast: (N, M) gradient back to (M,)."""
    if g.shape == shape:
        return g
    if len(shape) == 1 and len(g.shape) == 2 and g.shape[1] == shape[0]:
        return g.sum(axis=0)
    raise ValueError(f"cannot unbroadcast {g.shape} to {shape}")


def _check_same(a, b, op):
    if a.shape != b.shape:
        raise ValueError(f"{op}: shapes must match, got {a.shape} and {b.shape}")


# ---------------------------------------------------------------- ops
@register("add")
def _bw_add(out, parents, saved, grad):
    a, b = parents
    _accumulate(a, _unbroadcast(grad, a.shape))
    _accumulate(b, _unbroadcast(grad, b.shape))


@register("sub")
def _bw_sub(out, parents, saved, grad):
    a, b = parents
    _accumulate(a, _unbroadcast(grad, a.shape))
    _accumulate(b, _unbroadcast(-grad, b.shape))


@register("mul")
def _bw_mul(out, parents, saved, grad):
    a, b = parents
    _accumulate(a, _unbroadcast(grad * b.data, a.shape))
    _accumulate(b, _unbroadcast(grad * a.data, b.shape))


@register("matmul")
def _bw_matmul(out, parents, saved, grad):
    """For out = a @ b with a (m,k) and b (k,n):
         dA = grad @ b^T      -> (m,n) @ (n,k) = (m,k)
         dB = a^T @ grad      -> (k,m) @ (m,n) = (k,n)

    Written as plain array expressions so it runs on whichever module `backend.xp` is. The
    hand-written kernel version needed two different kernels (matmul_abt and matmul_atb) and a
    GPU dispatch that got the second one wrong -- it called the A@B^T kernel where A^T@B was
    needed and failed with the shapes not matching. The expression cannot get that wrong.
    """
    a, b = parents
    if a.requires_grad:
        _accumulate(a, grad @ b.data.T)
    if b.requires_grad:
        _accumulate(b, a.data.T @ grad)


@register("mask_last")
def _bw_mask_last(out, parents, saved, grad):
    """out[i, j] = x[i, j] * mask[j]. The mask is a CONSTANT, so the gradient is the upstream
    gradient times the same mask - no mask gradient, nothing to accumulate into."""
    _accumulate(parents[0], grad * saved["mask"])


def mask_last(x, mask, name=None):
    """Zero chosen COLUMNS of a (batch, features) tensor.

    Written for one specific job (2026-11-10): the copy path's logits on pure-symbol tokens. Measured
    reason, not a guess: on `the capital of france is` the concept path's symbol probability stays at
    0.007-0.008 for all 14 generated tokens while the copy path climbs 0.021 -> 0.965 and carries the
    whole backtick loop (docs/SYMBOL-FORENSICS.md). Masking the copy path's symbol columns removes the
    echo without touching the 36 concepts, which stay free to choose punctuation when they mean it.
    """
    m = backend.to_dev(backend.xp.asarray(backend.to_cpu(np.asarray(mask)), dtype=x.data.dtype))
    if m.ndim == 1:
        m = m.reshape((1, -1))
    if m.shape[-1] != x.data.shape[-1]:
        raise ValueError(f"mask_last: mask has {m.shape[1]} columns, tensor has {x.data.shape[1]}")
    return Tensor(x.data * m, x.requires_grad, name=name, _parents=(x,), _op="mask_last",
                  _saved={"mask": m})


@register("copy_pressure")
def _bw_copy_pressure(out, parents, saved, grad):
    """Forward: mean over rows of the probability mass sitting on tokens already visible in that row's window.
    Backward: scatter the upstream gradient onto exactly those (row, token) entries.

    Written for the copy-pressure penalty (2026-11-10). Measured need: the copy path puts 30.8-48.4% of its
    probability on tokens already in the window where frequency justifies 7-9%, and the rate GROWS with training -
    the 6-epoch flagship scored best and copied the hardest (docs/COPY-ECHO.md). A mask matrix would be
    (batch x vocabulary) floats per step; scattering into the visible positions costs 32 numbers per row.
    """
    # grad arrives on WHICHEVER device the loss ran on; np.asarray on a cupy scalar raises
    # "Implicit conversion to a NumPy array is not allowed" and killed the first launch of this arm.
    g_cpu = np.asarray(backend.to_cpu(grad))
    g = float(g_cpu.reshape(-1)[0]) if g_cpu.size == 1 else g_cpu
    idx, w, rows = saved["idx"], saved["w"], saved["rows"]
    d = backend.xp.asarray(g, dtype=parents[0].data.dtype)
    contrib = d * w / rows                      # (N, K)
    flat = backend.xp.zeros_like(parents[0].data)
    backend.xp.add.at(flat, (backend.xp.arange(idx.shape[0])[:, None], idx), contrib)
    _accumulate(parents[0], flat)


def copy_pressure(probs, idx, weight=None, name=None):
    """Mean probability mass that `probs` (N, V) places on the token ids in `idx` (N, K).

    `weight` (N, K) selects real positions; padding entries must be weighted 0 or the sum counts them. Repeats of
    the same id inside a window are summed once per occurrence, which is what "how much mass is on what I can see"
    means here.
    """
    idx = backend.to_dev(backend.xp.asarray(backend.to_cpu(np.asarray(idx)), dtype=backend.xp.int64))
    if idx.ndim == 1:
        idx = idx[None, :]
    if weight is None:
        w = backend.xp.ones_like(idx, dtype=probs.data.dtype)
    else:
        w = backend.to_dev(backend.xp.asarray(backend.to_cpu(np.asarray(weight)), dtype=probs.data.dtype))
    rows = float(idx.shape[0])
    if idx.shape[0] != probs.data.shape[0]:
        raise ValueError(f"copy_pressure: {idx.shape[0]} windows for {probs.data.shape[0]} rows")
    picked = probs.data[backend.xp.arange(idx.shape[0])[:, None], idx]     # (N, K)
    val = (picked * w).sum() / rows
    return Tensor(val, probs.requires_grad, name=name, _parents=(probs,), _op="copy_pressure",
                  _saved={"idx": idx, "w": w, "rows": rows})


@register("relu")
def _bw_relu(out, parents, saved, grad):
    x = parents[0]
    _accumulate(x, grad * (x.data > 0))


@register("sigmoid")
def _bw_sigmoid(out, parents, saved, grad):
    s = saved["out"]
    _accumulate(parents[0], grad * s * (1.0 - s))


def _scalar(x):
    """A true Python float from a 0-d, (1,), or scalar-valued array, on either device."""
    a = backend.to_cpu(x)
    if a.size != 1:
        raise ValueError(f"expected a scalar gradient, got shape {a.shape}")
    return float(a.reshape(-1)[0])


@register("sum")
def _bw_sum(out, parents, saved, grad):
    x = parents[0]
    _accumulate(x, backend.xp.full_like(x.data, _scalar(grad)))


@register("softmax_ce")
def _bw_softmax_ce(out, parents, saved, grad):
    """Fused: the gradient of the mean CE w.r.t. the logits, already divided by rows."""
    logits = parents[0]
    if not logits.requires_grad:
        return
    g = saved["dlogits"] * _scalar(grad)
    _accumulate(logits, g)


# ---------------------------------------------------------------- forward
def add(a, b):
    a = a if isinstance(a, Tensor) else Tensor(a)
    b = b if isinstance(b, Tensor) else Tensor(b)
    if a.shape != b.shape:
        if len(b.shape) == 1 and len(a.shape) == 2 and a.shape[1] == b.shape[0]:
            pass                                   # bias add, allowed
        else:
            raise ValueError(f"add: shapes {a.shape} and {b.shape} are not supported "
                             "(only equal shapes and (N,M)+(M,))")
    out = Tensor(a.data + b.data, a.requires_grad or b.requires_grad,
                 _parents=(a, b), _op="add")
    return out


def sub(a, b):
    a = a if isinstance(a, Tensor) else Tensor(a)
    b = b if isinstance(b, Tensor) else Tensor(b)
    _check_same(a, b, "sub")
    return Tensor(a.data - b.data, a.requires_grad or b.requires_grad, _parents=(a, b), _op="sub")


def mul(a, b):
    a = a if isinstance(a, Tensor) else Tensor(a)
    b = b if isinstance(b, Tensor) else Tensor(b)
    _check_same(a, b, "mul")
    return Tensor(a.data * b.data, a.requires_grad or b.requires_grad, _parents=(a, b), _op="mul")


def transpose(t):
    """Swap the last two axes. The gradient of a transpose is the same transpose.

    Added 2026-10-21 for the TIED direct path: the answer layer's readout must use the model's own
    embedding matrix, so the gradient has to flow back into that matrix. Without this op the tied
    path would be a dead end that trains nothing.
    """
    return Tensor(backend.xp.swapaxes(t.data, -1, -2), t.requires_grad,
                  _parents=(t,), _op="transpose")


@register("transpose")
def _bw_transpose(out, parents, saved, grad):
    _accumulate(parents[0], backend.xp.swapaxes(grad, -1, -2))


def matmul(a, b):
    if a.data.ndim != 2 or b.data.ndim != 2:
        raise ValueError(f"matmul: both inputs must be 2D, got {a.shape} and {b.shape}")
    return Tensor(a.data @ b.data, a.requires_grad or b.requires_grad,
                  _parents=(a, b), _op="matmul")


@register("bmm3")
def _bw_bmm3(out, parents, saved, grad):
    """Batched 3D matmul backward. out[n,a,b] = sum_j a[n,a,j] b'[n,j,b] where b' = b (plain) or
    b^T over the last two dims (`trans_b`), i.e. b keys (N,B,J) with scores a @ b^T.
      plain:  out[n,a,b] = Σ_j a[n,a,j] b[n,j,b]  -> dA = g·b  (einsum "nab,njb->naj")
                                                  -> dB = aᵀ·g  (einsum "nab,naj->njb")
      trans:  out[n,a,b] = Σ_j a[n,a,j] b[n,b,j]  -> dA = g·b  (einsum "nab,nbj->naj")
                                                  -> dB = gᵀ·a  (einsum "nab,naj->nbj")
    """
    a, b = parents
    xp = backend.xp
    if saved["trans_b"]:
        ga = xp.matmul(grad, b.data)                                  # g @ b
        gb = xp.matmul(xp.swapaxes(grad, -1, -2), a.data)             # g^T @ a
    else:
        ga = xp.matmul(grad, xp.swapaxes(b.data, -1, -2))             # g @ b^T
        gb = xp.matmul(xp.swapaxes(a.data, -1, -2), grad)             # a^T @ g
    _accumulate(a, ga)
    _accumulate(b, gb)


def bmm3(a, b, trans_b=False):
    """Batched matmul over the last two dims (numpy/cupy einsum). One op, exact backward."""
    if a.data.ndim != 3 or b.data.ndim != 3:
        raise ValueError(f"bmm3: both inputs must be 3D (N,*,*) got {a.shape} and {b.shape}")
    xp = backend.xp
    # SPEED FIX (measured): einsum patterns like "nab,naj->nbj" (used in the bmm3 BACKWARD) do not
    # map to a batched GEMM, so CuPy/NumPy take a slow path -- attention ran 8x slower with it
    # (4.5 min/epoch vs 33 s for the identical model without attention). Explicit batched matmuls
    # with a transpose hit cuBLAS: identical arithmetic, verified equal to the einsum version
    # (max abs diff printed by run_verify_bmm3.sh) before this replaced it.
    if trans_b:
        out = xp.matmul(a.data, xp.swapaxes(b.data, -1, -2))
    else:
        out = xp.matmul(a.data, b.data)
    return Tensor(out, a.requires_grad or b.requires_grad, _parents=(a, b),
                  _op="bmm3", _saved={"trans_b": bool(trans_b)})


@register("softmax_rows")
def _bw_softmax_rows(out, parents, saved, grad):
    """Row softmax over the last axis. dX = P * (g - sum(P*g, axis=-1, keepdims))."""
    x = parents[0]
    p = saved["p"]
    _accumulate(x, p * (grad - (p * grad).sum(axis=-1, keepdims=True)))


def softmax_rows(x):
    """Numerically stable softmax over the LAST axis, probabilities kept for the backward."""
    xp = backend.xp
    m = xp.max(x.data, axis=-1, keepdims=True)
    e = xp.exp(x.data - m)
    p = e / e.sum(axis=-1, keepdims=True)
    return Tensor(p, x.requires_grad, _parents=(x,), _op="softmax_rows", _saved={"p": p})


@register("reshape")
def _bw_reshape(out, parents, saved, grad):
    """The gradient of a reshape is the inverse reshape. Nothing else changes."""
    x = parents[0]
    _accumulate(x, backend.xp.reshape(grad, saved["in_shape"]))


def reshape(x, shape):
    """A pure reinterpretation of the same numbers: (B*P, D) <-> (B, P*D).

    Needed by the image front-end: patches are projected as a flat (B*P, pd) matrix with ONE shared
    projection, then reinterpreted as (B, P*D) so the concept layer sees one row per image -- the
    same shape it sees for a text window of 16 words.
    """
    return Tensor(x.data.reshape(shape), x.requires_grad, _parents=(x,), _op="reshape",
                  _saved={"in_shape": tuple(x.data.shape)})


@register("concat")
def _bw_concat(out, parents, saved, grad):
    """Split the gradient back along the concatenation axis, in the same order."""
    axis, shapes = saved["axis"], saved["shapes"]
    idx = 0
    for p, s in zip(parents, shapes):
        sl = [slice(None)] * grad.ndim
        sl[axis] = slice(idx, idx + s)
        _accumulate(p, grad[tuple(sl)])
        idx += s


def concat(parts, axis=1):
    """Join tensors along an axis. Needed by the VL model: image patch features and caption token
    features are concatenated and fed to the SAME concept layer, which is what makes it one network
    rather than two."""
    parts = list(parts)
    shapes = [p.data.shape[axis] for p in parts]
    return Tensor(backend.xp.concatenate([p.data for p in parts], axis=axis),
                  any(p.requires_grad for p in parts), _parents=tuple(parts), _op="concat",
                  _saved={"axis": axis, "shapes": shapes})


def relu(x):
    return Tensor(backend.xp.maximum(x.data, 0), x.requires_grad, _parents=(x,), _op="relu")


def sigmoid(x):
    """Numerically stable: np.exp overflows for large negative inputs, which warns and returns inf
    even though the sigmoid itself is perfectly well defined there. Clamping the exponent keeps
    the value correct and the run quiet -- an overflow warning in a training loop trains people to
    ignore warnings."""
    z = backend.xp.clip(-x.data, -60.0, 60.0)
    s = 1.0 / (1.0 + backend.xp.exp(z))
    return Tensor(s, x.requires_grad, _parents=(x,), _op="sigmoid", _saved={"out": s})


def rmsnorm(x, g, eps=1e-6):
    """Normalise each row to unit root-mean-square, then scale by a learned per-feature gain.

        y = x / sqrt(mean(x^2) + eps) * g

    WHY (2026-12-04). The model had NO normalisation anywhere -- only weight-init scaling -- while
    the input to the concept layer is a flattened 64-token embedding whose scale varies a lot between
    windows. That makes the first layer's effective learning rate depend on the batch, and the
    measured symptom is that both chat arms climb slowly and the plain network (which has no such
    bottleneck) learns faster. This is the standard fix and it is the "norm" knob that was missing.

    The backward is hand-written, so it is verified numerically in float64 by
    lens/scripts/gradcheck_rmsnorm.py before any training run is allowed to use it.
    """
    xp = backend.xp
    ms = xp.mean(x.data * x.data, axis=1, keepdims=True)
    r = 1.0 / xp.sqrt(ms + eps)
    y = x.data * r * g.data
    return Tensor(y, x.requires_grad or g.requires_grad, _parents=(x, g), _op="rmsnorm",
                  _saved={"x": x.data, "r": r, "g": g.data, "y": y, "D": x.data.shape[1]})


@register("rmsnorm")
def _bw_rmsnorm(out, parents, saved, grad):
    x, g = parents
    xa = saved["x"]          # arrays, not Tensors: the parents are Tensors and arithmetic on them
    ga = saved["g"]          # builds graph nodes instead of computing values
    r = saved["r"]
    y = saved["y"]
    D = saved["D"]
    if g.requires_grad:
        dg = (grad * xa * r).sum(axis=0)
        g.grad = dg if g.grad is None else g.grad + dg
    if x.requires_grad:
        # y_j = g_j * x_j * r(x);  with t = sum_j grad_j * y_j  this is the closed form of
        # dy/dx including the path through r, and it is checked against finite differences.
        t = (grad * y).sum(axis=1, keepdims=True)
        dx = r * grad * ga - (r * r / D) * xa * t
        x.grad = dx if x.grad is None else x.grad + dx


@register("embedding")
def _bw_embedding(out, parents, saved, grad):
    """Scatter the window gradient back into the embedding rows that were looked up.

    This is an OP, not a closure. The old engine attached a closure to the output tensor to do
    exactly this, which is what created the reference cycles the L1 gate exists to prevent. A
    first attempt at this model re-introduced the closure out of habit and crashed immediately
    with "'Tensor' object has no attribute '_backward'" -- the new engine has no such attribute
    by design, so the mistake cannot survive.
    """
    emb = parents[0]
    if not emb.requires_grad or grad is None:
        return
    ids, W, D = saved["ids"], saved["W"], saved["D"]
    g = grad.reshape(len(ids), W, D)
    acc = backend.xp.zeros_like(emb.data)
    backend.xp.add.at(acc, ids, g)
    _accumulate(emb, acc)


def embedding(emb, ids, window, d):
    """Look up one embedding row per token and flatten the window. Returns (N, window*d).

    The ids stay on the HOST -- they are integer indices, not numbers to compute with, and cupy
    accepts a numpy integer array for fancy indexing.
    """
    ids = np.asarray(ids)
    E = emb.data[ids]
    return Tensor(E.reshape(len(ids), -1), emb.requires_grad, _parents=(emb,),
                  _op="embedding", _saved={"ids": ids, "W": window, "D": d})


def sum_all(x):
    v = x.data.sum()
    return Tensor(v, x.requires_grad, _parents=(x,), _op="sum")


def softmax_ce(logits, labels, class_weights=None, sample_weights=None):
    """Fused softmax + cross-entropy, computed on whichever device the logits live on.

    `class_weights` (optional) is indexed BY LABEL: w[lab] re-weights each sample by its label's
    weight. That is the existing behaviour and is left untouched.

    `sample_weights` (optional) is indexed BY SAMPLE: one value per row, already in the order of
    `logits`. This exists for ASSISTANT-ONLY chat training, where each target token either belongs to
    the assistant's turn (weight 1) or the human's (weight 0). It is deliberately a SEPARATE argument
    from class_weights: class_weights means "this LABEL matters more", sample_weights means "this
    POSITION matters more", and collapsing the two would silently change the medical runs that
    already depend on the label semantics.

    Numerically stable (max subtraction) and written as array expressions, so there is no
    separate CPU and GPU implementation to drift apart. The old hand-written pair had a sign
    error in the loss that the L0 gate caught, and the GPU version of it was a separate file.

    `class_weights` (optional) re-weights each sample by its LABEL's weight, normalised by the mean
    weight so the loss scale stays comparable to the unweighted version:

        L = (1/N) * sum_i (w_{y_i} / mean(w)) * (-log p_{i,y_i})
        dL/dz_ij = (1/N) * (w_{i} / mean(w)) * (p_ij - delta_{ij})

    WHY IT EXISTS: the medical VQA run collapsed onto the answer "no", which was 41.41% of the test
    answers -- exactly the majority baseline, to the digit. The model found the free lunch and
    stopped. Weighting by inverse label frequency takes the free lunch away.
    """
    labels = np.ascontiguousarray(labels, dtype=np.int32)
    x = logits.data
    rows = x.shape[0]
    z = x - x.max(axis=1, keepdims=True)
    e = backend.xp.exp(z)
    probs = e / e.sum(axis=1, keepdims=True)
    idx = backend.xp.arange(rows)
    lab = backend.to_dev(labels)

    if class_weights is None and sample_weights is None:
        w_sample = None
        loss = float(backend.to_cpu(-backend.xp.log(probs[idx, lab] + 1e-12).mean()))
        dlog = probs
        dlog[idx, lab] -= 1.0
        dlog /= float(rows)
    else:
        if sample_weights is not None:
            # per-POSITION weights (already in row order). Normalised by the mean so the loss scale
            # stays comparable to the unweighted run, exactly as class_weights does.
            w_sample = backend.to_dev(np.asarray(sample_weights, dtype=current_dtype()))
        else:
            # per-LABEL weights: unchanged existing behaviour
            w = backend.to_dev(np.asarray(class_weights, dtype=current_dtype()))
            w_sample = w[lab]
        w_sample = w_sample / backend.xp.maximum(w_sample.mean(), 1e-12)
        loss = float(backend.to_cpu(-(w_sample * backend.xp.log(probs[idx, lab] + 1e-12)).mean()))
        dlog = probs * w_sample[:, None]
        dlog[idx, lab] -= w_sample
        dlog /= float(rows)

    return Tensor(loss, logits.requires_grad, _parents=(logits,), _op="softmax_ce",
                  _saved={"dlogits": dlog, "probs": probs, "w_sample": w_sample})


@register("pg_loss")
def _bw_pg_loss(out, parents, saved, grad):
    """d/dlogits of  -(1/N) sum_i adv_i * log p_i(sampled_i)  is already stored, divided by rows."""
    logits = parents[0]
    if not logits.requires_grad:
        return
    _accumulate(logits, saved["dlogits"] * _scalar(grad))


def pg_loss(logits, sampled, advantage):
    """Policy-gradient (REINFORCE) loss for ONE decision per row. Written for our own RL trainer.

        L = -(1/N) * sum_i  advantage_i * log softmax(logits_i)[sampled_i]

        dL/dz_ij = -(1/N) * advantage_i * (p_ij - delta_{j, sampled_i})

    `sampled` is the token index the model actually chose (drawn from its own distribution, or argmax),
    and `advantage` is the reward minus a baseline, computed OUTSIDE this op. Both are treated as
    constants: no gradient flows through a sample and none flows through a reward. That is the
    score-function estimator, and it is the reason a reward can contain things a cross-entropy loss
    cannot express - repetition, confidence honesty, length, anything checkable.

    WHY IT EXISTS: supervised next-token training can only imitate. Every anti-repetition lever tried on
    2026-11-10 was a patch on the outside of that objective (symbol mask, decode guard, copy penalty,
    exposure bias) and every one of them failed by its final epoch. A reward that charges for repetition
    puts the requirement inside the objective instead.

    The advantage is NOT normalised here on purpose. Whether a baseline exists, what it is, and whether the
    reward is divided by its own scale are training-method decisions that belong in the trainer where they
    can be recorded and ablated, not hidden in an op.
    """
    if not isinstance(logits, Tensor):
        logits = Tensor(logits)
    arr = np.ascontiguousarray(sampled, dtype=np.int64)
    if arr.ndim != 1:
        raise ValueError(f"pg_loss: sampled must be 1-D, got shape {arr.shape}")
    x = logits.data
    rows = x.shape[0]
    if arr.shape[0] != rows:
        raise ValueError(f"pg_loss: {rows} logit rows but {arr.shape[0]} sampled tokens")
    if int(arr.min()) < 0 or int(arr.max()) >= x.shape[1]:
        raise ValueError(f"pg_loss: sampled token out of range for {x.shape[1]} classes")
    adv = np.ascontiguousarray(advantage, dtype=current_dtype()).reshape(-1)
    if adv.shape[0] != rows:
        raise ValueError(f"pg_loss: {rows} logit rows but {adv.shape[0]} advantages")

    z = x - x.max(axis=1, keepdims=True)
    e = backend.xp.exp(z)
    probs = e / e.sum(axis=1, keepdims=True)
    idx = backend.xp.arange(rows)
    lab = backend.to_dev(arr)
    a = backend.to_dev(adv)
    loss = float(backend.to_cpu(-(a * backend.xp.log(probs[idx, lab] + 1e-12)).mean()))
    dlog = probs
    dlog[idx, lab] -= 1.0
    dlog *= a[:, None]
    dlog /= float(rows)
    return Tensor(loss, logits.requires_grad, _parents=(logits,), _op="pg_loss",
                  _saved={"dlogits": dlog, "probs": probs})


@register("scale_cols")
def _bw_scale_cols(out, parents, saved, grad):
    """x (N,V) scaled per column by v (V,).  dx = g * v      dv = sum over rows of (g * x)"""
    x, v = parents
    if x.requires_grad:
        _accumulate(x, grad * v.data)
    if v.requires_grad:
        _accumulate(v, (grad * x.data).sum(axis=0))


def scale_cols(x, v):
    """Multiply every row of `x` by the per-column vector `v`.

    Added for the POINTER GATE (2026-11-11). The pointer pathway copies held-out words at 66.3% on its own but the full
    model scores 0.5%, because its logits are summed with pathways trained for days on corpus statistics and simply
    outvote it (docs/history/POINTER-WORKS-DROWNED-OUT.md). A learned per-token gate lets the network turn the pointer
    up when the task is a lookup. `mul` cannot do this job: it requires matching shapes, and the pointer logits are
    (N,V) against a (V,) gate.

    Initialised to 1.0 by the caller, so attaching the gate changes nothing at step zero.
    """
    if not isinstance(x, Tensor) or not isinstance(v, Tensor):
        raise ValueError("scale_cols: both arguments must be Tensors")
    if x.data.ndim != 2:
        raise ValueError(f"scale_cols: x must be 2D (N,V), got {x.shape}")
    if v.data.shape != (x.data.shape[1],):
        raise ValueError(f"scale_cols: v must have shape ({x.data.shape[1]},), got {v.shape}")
    return Tensor(x.data * v.data[None, :], x.requires_grad or v.requires_grad,
                  _parents=(x, v), _op="scale_cols")


@register("scale_rows")
def _bw_scale_rows(out, parents, saved, grad):
    """x (N,V) scaled per ROW by g (N,).   dx = g * grad      dg = sum over columns of (grad * x)"""
    x, g = parents
    if x.requires_grad:
        _accumulate(x, grad * g.data[:, None])
    if g.requires_grad:
        _accumulate(g, (grad * x.data).sum(axis=1))


def scale_rows(x, g):
    """Multiply every column of `x` by the per-ROW vector `g`.

    Added for the CONFIDENCE GATE (2026-11-11). Evidence that forced it: the pointer copies held-out words at 58.0% on
    its own, but the moment any second pathway is trained on the corpus, that pathway outvotes it and held-out copying
    falls to 0.2-8.5%. Freezing the pointer does not help either - measured 0.2% with the pointer frozen at 58.0% -
    because a fixed weight cannot express "trust the pointer only when the pointer is sure". A per-row gate can, because
    the row factor is computed from the pointer's own confidence in that example.

    `scale_cols` scales per token and `mul` needs equal shapes; neither can do this job.
    """
    if not isinstance(x, Tensor) or not isinstance(g, Tensor):
        raise ValueError("scale_rows: both arguments must be Tensors")
    if x.data.ndim != 2:
        raise ValueError(f"scale_rows: x must be 2D (N,V), got {x.shape}")
    if g.data.shape != (x.data.shape[0],):
        raise ValueError(f"scale_rows: g must have shape ({x.data.shape[0]},), got {g.shape}")
    return Tensor(x.data * g.data[:, None], x.requires_grad or g.requires_grad,
                  _parents=(x, g), _op="scale_rows")
