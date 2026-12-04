"""lens/model.py — the readable model, on our own tensors and our own kernels.

    window tokens -> embedding -> NAMED concept layer -> answer layer -> next token

The concept layer is the middle. The answer layer sees ONLY the concepts, so the model's reasons
are always named concepts and explain() can be exact.

DESIGN DECISIONS THAT COME FROM THE OLD PROJECT'S FAILURES
----------------------------------------------------------
* **Concept targets are a REQUIRED constructor argument.** In the old code they lived in a
  module-level global that one env setting left as None, so a run trained on the wrong concept
  set while the audit compared a different one -- and reported 0/9 on a model that was fine.
  Here there is no global to get wrong.
* **The concept loss weight is applied EXPLICITLY and is returned in `parts`**, so a run can be
  checked for whether the auxiliary loss was actually active. The old project never logged it.
* **The balanced positive weight is applied**, computed from the TRAIN support. In the old code
  the weight was computed and it was never clear it was used.
* **Activation sparsity is a switch** with a stated default, because a sparsity penalty fights
  exactly the concepts that must fire often.
"""
import numpy as np

from lens import tensor as T
from lens import _capi as C
import os as _os
from lens import backend

# OPT-IN, OFF BY DEFAULT (2026-11-13). When route is on, forward() captures the route base BEFORE the direct path contributes, so the
# dmix term is computed and discarded (measured: drift exactly 0.0000, zeroing it changes nothing). Setting GLASSNET_ROUTE_DIRECT=1
# makes the base include the direct term. It is OFF by default because enabling it on a checkpoint TRAINED under the old ordering
# collapses accuracy 14.75% -> 0.25% (docs/ROUTE-FIX-NEEDS-RETRAIN.md): the fix needs retraining and must not silently reinterpret
# existing checkpoints.
ROUTE_INCLUDES_DIRECT = _os.environ.get("GLASSNET_ROUTE_DIRECT", "0") == "1"

# SKIP BUILDING A PATHWAY THAT CANNOT BE USED (2026-11-13). With route on, the direct term is computed every step and discarded
# (measured: drift exactly 0.0000; docs/ROUTE-VS-DIRECT-VERDICT.md). Wiring the term back in is much worse (copy -82.8 points), so the
# repair is to not build it: GLASSNET_ROUTE_SKIP_DIRECT=1 leaves self.dmix as None when route is on, which changes no behaviour and
# saves 8,388,608 parameters plus the model's largest matmul. OFF by default so every existing checkpoint loads byte-identical.
ROUTE_SKIP_DIRECT = _os.environ.get("GLASSNET_ROUTE_SKIP_DIRECT", "0") == "1"
from lens.numeric import MagnitudeLayer, NumericHead, num_mse


class Dense:
    """A plain affine layer: y = x @ W + b, with our own init and our own kernels."""

    def __init__(self, in_features, out_features, rng, name="dense"):
        scale = (2.0 / in_features) ** 0.5          # He init for ReLU-family activations
        self.W = T.Tensor(backend.to_dev(rng.standard_normal((in_features, out_features))
                                         .astype(np.float32) * scale),
                          requires_grad=True, name=f"{name}.W")
        self.b = T.Tensor(backend.to_dev(np.zeros(out_features, dtype=np.float32)),
                          requires_grad=True, name=f"{name}.b")

    def __call__(self, x):
        return T.add(T.matmul(x, self.W), self.b)

    def parameters(self):
        return [self.W, self.b]


class CausalSelfAttention:
    """Self-attention over the window, BEFORE the concept layer (one architectural change).

    Window tokens are contextualized first: q,k,v projections (own Dense-style weights, own
    matmuls), batched scores WxW, causal mask (token i sees only tokens <= i), row-softmax,
    weighted values, one output projection. The concept layer then reads CONTEXTUALIZED tokens,
    so a concept like "mentions_weather" can mean "the context is weather-ish", not just
    "this exact token appears". explain() is unchanged: the answer layer still sees only concepts.
    """

    def __init__(self, d, window, rng, name="attn"):
        self.D, self.W = int(d), int(window)
        # Attention scaling (1/sqrt(d) on the scores) is folded into the Q/K init: scaling each
        # projection by d^-1/4 scales q@k^T by d^-1/2. This avoids a broadcast-multiply, which
        # the engine deliberately does not have (mul is strict same-shape; only add broadcasts).
        attn_scale = d ** -0.25
        scale = (2.0 / d) ** 0.5 * attn_scale
        self.Wq = T.Tensor(backend.to_dev(rng.standard_normal((d, d)).astype(np.float32) * scale),
                           requires_grad=True, name=f"{name}.Wq")
        self.Wk = T.Tensor(backend.to_dev(rng.standard_normal((d, d)).astype(np.float32) * scale),
                           requires_grad=True, name=f"{name}.Wk")
        self.Wv = T.Tensor(backend.to_dev(rng.standard_normal((d, d)).astype(np.float32) * scale),
                           requires_grad=True, name=f"{name}.Wv")
        self.Wo = T.Tensor(backend.to_dev(rng.standard_normal((d, d)).astype(np.float32) * scale),
                           requires_grad=True, name=f"{name}.Wo")
        # causal mask: +0 on the main diagonal and below, -1e9 above it. Constant, (W, W),
        # broadcast to (N, W, W) per call as a zero-copy view (the engine's add only supports
        # (N,M)+(M,) bias broadcasts, so the mask is widened explicitly).
        mask_np = np.triu(np.full((self.W, self.W), -1e9, dtype=np.float32), k=1)
        self.mask_np = mask_np
        self.mask_dev = backend.to_dev(mask_np)

    def __call__(self, x):
        # x is the flattened window embedding (N, W*D)
        N, WD = x.data.shape
        assert WD == self.W * self.D, f"attention expects W*D={self.W*self.D}, got {WD}"
        mask3 = T.Tensor(backend.xp.broadcast_to(self.mask_dev, (N, self.W, self.W)),
                         requires_grad=False, name="attn.mask3")
        xr = T.reshape(x, (N * self.W, self.D))
        q = T.reshape(T.matmul(xr, self.Wq), (N, self.W, self.D))
        k = T.reshape(T.matmul(xr, self.Wk), (N, self.W, self.D))
        v = T.reshape(T.matmul(xr, self.Wv), (N, self.W, self.D))
        s = T.bmm3(q, k, trans_b=True)             # (N, W, W) scores = q @ k^T (already scaled)
        s = T.add(s, mask3)                        # causal
        p = T.softmax_rows(s)                      # (N, W, W)
        o = T.bmm3(p, v)                           # (N, W, D)
        o = T.reshape(o, (N * self.W, self.D))
        o = T.matmul(o, self.Wo)                   # (N*W, D) shared output projection
        return T.reshape(o, (N, WD))               # back to the flattened window shape

    def parameters(self):
        return [self.Wq, self.Wk, self.Wv, self.Wo]


class LensNet:
    """The readable network. `concepts` is required: a model with no named concepts is not
    this architecture."""

    def __init__(self, vocab_size, concepts, d=64, window=8, seed=0,
                 lam_concept=0.1, lam_act=0.2, lam_w=1.0, lam_decorr=0.0, lam_answer_content=0.0, structural_answer=False, structural_rank=32, lam_corr_norm=0.0, structural_scale=1.0, concept_target="window", attention=False, mtp=1, numeric=False,
                 direct=False, direct_rank=16, direct_mode="lowrank", copy_symbol_ids=None, pointer=False,
                 pointer_qk=False, pointer_gate=False, pointer_only=False, conf_gate=False, amp_gate=False, sep_emb=False, route=False, idptr=False):
        concepts = list(concepts)
        if not concepts:
            raise ValueError("LensNet needs at least one named concept; the concept layer IS "
                             "the architecture. Pass concepts=[Concept(...), ...].")
        self.concepts = concepts
        self.K = len(concepts)
        # OPTIONAL POINTER (2026-11-11). The copy task proved this architecture cannot select one position out of its
        # window: 17.5% on taught words, 0.0% on held-out at every checkpoint (docs/history/COPY-TASK-STRUCTURAL.md).
        # With the pointer, every position is scored against the last position, softmax gives readable weights, and the
        # weighted pick goes through ptrW and the TIED embedding table, so "attend to position t" means "output the
        # token at position t". Initialised at 0.5 * identity so the copy path starts near-identity. Off by default, so
        # every existing checkpoint stays byte-identical.
        self.pointer = bool(pointer)
        self.ptrW = None
        self.last_alpha = None
        self._route_base = None
        self._route_gate = None
        # LEARNED MATCHING (2026-11-11). With the query fixed to the last position's embedding, the 15,000-step arm
        # memorised its training windows exactly (loss 0.0055) and still copied held-out words at 0.2%: it learned
        # "which answer goes with this window", not "copy the thing I am looking at". Wq and Wk let the model learn
        # WHAT to look for and WHAT to match it against, which is the part a fixed query cannot do.
        self.pointer_qk = bool(pointer_qk)
        self.Wq = None
        self.Wk = None
        # GATE ON THE POINTER (2026-11-11). The pointer copies held-out words at 66.3% alone but the assembled model
        # scores 0.5%: its logits are summed with pathways trained for days on corpus statistics, which outvote it.
        # A learned per-token gate lets the network turn the pointer up for lookups. Initialised to 1.0, so attaching
        # the gate changes nothing at step zero and every difference is attributable to what it learns.
        self.pointer_gate = bool(pointer_gate)
        self.ptrgate = None
        # POINTER-ONLY MODE (2026-11-11). The gate could not help (93.2% taught / 0.5% held-out) because a shared gate
        # is trained by a loss computed on TAUGHT words only: on those the model already wins through the other
        # pathways, so nothing pushes the gate up, and held-out words contribute no gradient at all. So the honest test
        # is to remove the competing pathways and see whether the assembled model then reproduces what the isolated
        # pointer already does (66.3% held-out).
        self.pointer_only = bool(pointer_only)
        # CONFIDENCE GATE (2026-11-11). Evidence: the pointer copies 58.0% of held-out words on its own, but any second
        # pathway trained on the corpus outvotes it (0.2-8.5% held-out), and FREEZING the pointer does not help either
        # (measured 0.2% with the pointer frozen at 58.0%). A fixed or frozen weight cannot express "trust the pointer
        # only when it is sure". This gate is a 2-parameter function of the pointer's own sharpness: how much of the
        # position mass sits on its top position. Sharp pointer -> gate opens; vague pointer -> gate closes.
        self.conf_gate = bool(conf_gate)
        self.amp_gate = bool(amp_gate)
        # SEPARATE EMBEDDING FOR THE COPY PATHWAY (2026-11-11). Measured: freezing ptrW/Wq/Wk does NOT protect the
        # pointer, because it reads the SHARED embedding table, which 90% corpus batches keep updating - its 58.0%
        # held-out ability fell to 0.2% with all of its own matrices frozen. A separate table (V x D) gives the copy
        # pathway a space that only its own objective can move, so language training cannot erode it.
        self.sep_emb = bool(sep_emb)
        self.pemb = None
        # ROUTE instead of ADD (2026-11-11). Measured with tools/pointer_alpha_mixed.py on the trainer's own items: on
        # held-out words the pointer's attention still lands on the correct slot with 0.77 of its mass (chance 0.031) and
        # its own answer is right 58-63% of the time, but the assembled model outputs it only 0.5-14.8% of the time. The
        # operation is intact and the SUM outvotes it. Adding a small correct voice to a loud wrong one loses; a SWITCH
        # between the two readouts is a routing decision and does not need to out-sum anything.
        self.route = bool(route)
        # IDENTITY POINTER READOUT (2026-11-11). Measured on early_s0_best (the 70.2% checkpoint): replacing the learned
        # 512x512 ptrW with the identity raised held-out copying from 71.5% to 85.3% on the same items. The identity is
        # not a trick, it is the honest form of copying: (alpha-weighted window embedding) @ E^T is the attention-weighted
        # sum of one-hot token scores, so "attend to position t" literally means "output the token at position t". It also
        # leaves nothing for language training to overwrite.
        self.idptr = bool(idptr)
        # Built HERE, in the constructor, not only in the trainer. parameters() lists these when the flags are set, so
        # a checkpoint saved with a gate and reloaded through api.load() crashed with
        # "'NoneType' object has no attribute 'name'" - the model claimed parameters it had never created.
        self.Wg = None
        self.bg = None
        self.kamp = None
        if self.conf_gate:
            self.Wg = T.Tensor(backend.to_dev(np.asarray([[4.0]], dtype=T.current_dtype())), requires_grad=True,
                               name="Wg")
            self.bg = T.Tensor(backend.to_dev(np.asarray([-2.0], dtype=T.current_dtype())), requires_grad=True,
                               name="bg")
        if self.amp_gate:
            self.kamp = T.Tensor(backend.to_dev(np.asarray([1.0], dtype=T.current_dtype())), requires_grad=True,
                                 name="kamp")
        self.V, self.D, self.W = int(vocab_size), int(d), int(window)
        self.lam_concept = float(lam_concept)
        self.lam_act = float(lam_act)
        self.lam_w = float(lam_w)
        # DECORRELATION PENALTY (2026-11-15): sum of squared off-diagonal entries of the concept second-moment matrix over the
        # batch. Targets the one measured candidate for the breadth ceiling - the effective dimensionality of the concept cloud,
        # which supervision strength left at 9.7-11.0 of 53 across a 3x breadth range (docs/history/BREADTH-IS-SUPERVISION.md).
        # Default 0.0 so every existing checkpoint and arm is byte-identical in behaviour.
        self.lam_decorr = float(lam_decorr)
        # OUTPUT-SIDE CONCEPT SUPERVISION (2026-11-16). LOOK INSIDE FIRST: a concept neuron is a near-perfect detector on the way IN
        # (trained-label AUROC 0.9997-0.9999) and a diffuse knob on the way OUT - the share of its answer row landing on its own
        # trained words is 0.0008 at the median, and ZERO of 53 concepts reach 0.05; the rank correlation between the two sides is
        # -0.307 (docs/history/LOOK-INSIDE-INOUT.md). lam_concept supervises only the activations, so the answer matrix learned its
        # rows from next-token prediction alone, and explain() attributes answers to rows whose label was never attached to what the
        # row does. This term trains the missing half. Default 0.0 so every existing checkpoint stays byte-identical in behaviour.
        self.lam_answer_content = float(lam_answer_content)
        self.seed = int(seed)
        # COPY-PATH SYMBOL MASK (2026-11-10). Measured cause of the punctuation loop: on
        # `the capital of france is` the concept path's symbol probability stays at 0.007-0.008 for all 14
        # generated tokens while the copy path (dmix -> tied embedding) climbs 0.021 -> 0.965 and supplies the
        # loop (docs/SYMBOL-FORENSICS.md). With copy_symbol_ids given, the copy path is not allowed to emit a
        # pure-symbol token; the 36 concepts still can, so punctuation stays possible when it is meant.
        self.copy_symbol_ids = [int(i) for i in copy_symbol_ids] if copy_symbol_ids else []
        self.sym_mask = None
        # MULTI-TOKEN PREDICTION (added 2026-10-18). mtp=2 adds a SECOND answer head that predicts the
        # token AFTER the next one from the same concept representation. Published reason to do this
        # here: the benefit of 2-token prediction is reported to be LARGEST for models at or below 30M
        # non-embedding parameters and to disappear above 100M (arXiv:2404.19737), and our target model
        # is capped at 20M. Default mtp=1 changes nothing for existing runs or checkpoints, which
        # matters because load() refuses a mismatched parameter set.
        self.mtp = int(mtp)
        if self.mtp < 1:
            raise ValueError("mtp must be >= 1")
        self.lam_mtp = 1.0

        # balanced positive weight per concept, from the declared support. A concept present in
        # 25% of windows needs weight (1-0.25)/0.25 = 3.0; one present in 3% needs 32.0.
        pw = []
        for c in concepts:
            s = max(float(c.support), 1e-6) if c.support is not None else 0.5
            pw.append((1.0 - s) / s)
        self.pos_weight = np.asarray(pw, dtype=np.float32)

        rng = np.random.default_rng(seed)
        self.emb = T.Tensor(backend.to_dev(rng.standard_normal((self.V, self.D))
                                           .astype(np.float32) * self.D ** -0.5),
                            requires_grad=True, name="emb")
        if self.copy_symbol_ids:
            mm = np.ones(self.V, dtype=np.float32)
            mm[np.asarray(self.copy_symbol_ids, dtype=np.int64)] = 0.0
            self.sym_mask = mm
        self.attention = attention
        self.attn = CausalSelfAttention(self.D, self.W, rng, name="attn") if attention else None
        self.concept = Dense(self.D * self.W, self.K, rng, name="concept")
        self.answer = Dense(self.K, self.V, rng, name="answer")
        # STRUCTURAL ANSWER ROWS (2026-11-16). docs/history/MEANING-BRACKET.md measured three ways to give concept rows meaning AFTER
        # training and all three failed: a penalty costs ~700 accuracy points per unit of own-word mass, pure structural rows reach
        # 0.9200 mass and collapse accuracy to 0.0073, and a post-hoc blend has no useful middle. The direction built from a concept's
        # own words is nearly orthogonal to the direction that predicts the next token IN THE GEOMETRY THIS MODEL LEARNED - so the
        # geometry has to be trained under the constraint instead. Here the row is
        #       row_c = (mean of E over concept c's own word ids) @ E^T / sqrt(D)  +  A_c B
        # The structural part makes the row's meaning a property of the trained embeddings rather than of a free matrix; A (K,r), zero
        # initialised, times B (r,V) is a learned low-rank correction that must earn its place, since at step 0 it is exactly zero.
        # No learnable per-row scale: a scale could shrink the structural term back to nothing, which would defeat the purpose.
        # CORRECTION-NORM PENALTY (2026-11-16). The first structural arm showed the correction is an ESCAPE HATCH: at epoch 1 the
        # learned A@B carried 1.0000 of every row's energy, median norm 46.89 against the structural term's 0.27, and own-word mass was
        # still 0.0008 (lens/runs/AUTOPILOT-LOG.md, 08:45). Blocking a learnable SCALE on the structural term was not enough, because
        # nothing stopped the correction GROWING. This term prices that growth: lam * mean_k(||A_c B||^2).
        self.lam_corr_norm = float(lam_corr_norm)
        self.concept_target = str(concept_target)
        self.structural_answer = bool(structural_answer)
        self.structural_rank = int(structural_rank)
        if self.structural_answer:
            _M = np.zeros((self.K, self.V), dtype=np.float32)
            for _k, _cpt in enumerate(self.concepts):
                _ids = np.asarray(getattr(_cpt, "ids", []), dtype=np.int64)
                if _ids.size == 0:
                    raise RuntimeError("structural_answer=True but concept %r carries no token ids: refusing to run" % getattr(_cpt, "name", _k))
                _M[_k, _ids] = 1.0 / float(_ids.size)
            _M /= np.sqrt(float(self.D))     # folded here because T.mul does not broadcast a scalar
            # FIXED SCALE (2026-11-16). Measured: the structural rows come out with median norm 0.28 while a useful correction reaches
            # 19-47, so the SHARE of the row carried by meaning is ~0.0002 no matter how tightly the correction is priced - the ratio is
            # lost before the price acts. This is a CONSTANT, not a learnable parameter: it changes the row's magnitude so the structural
            # term can compete, and cannot be used to shrink it back to nothing.
            _M = _M * float(structural_scale)
            self._Mmat = T.Tensor(backend.to_dev(_M))
            if self.structural_rank > 0:
                self.ans_A = T.Tensor(backend.to_dev(np.zeros((self.K, self.structural_rank), dtype=np.float32)),
                                      requires_grad=True, name="ans_A")
                self.ans_B = T.Tensor(backend.to_dev((rng.standard_normal((self.structural_rank, self.V)) *
                                                      (1.0 / np.sqrt(max(1, self.structural_rank)))).astype(np.float32)),
                                      requires_grad=True, name="ans_B")
            else:
                # RANK 0 = PURE STRUCTURAL: no learned correction at all. Added 2026-11-16 as the fallback the corr-norm falsifier
                # names, because the unconstrained correction kept growing (norm 46.89 at ep1 -> 87.42 at ep6) and carried 0.9999 of
                # every row's energy. With no correction the row is EXACTLY its own vocabulary's geometry, so meaning is not something
                # the model can trade away - the only question left is what prediction costs.
                self.ans_A = None
                self.ans_B = None
        # the extra head exists ONLY when mtp >= 2, so every existing checkpoint keeps loading
        self.answer2 = Dense(self.K, self.V, rng, name="answer2") if self.mtp >= 2 else None
        # THE NUMERIC / MAGNITUDE PATH (2026-10-20, PLAN item (d)). Off by default so every existing
        # checkpoint keeps loading byte-identical: with numeric=False no parameter is added, nothing in
        # forward changes, and save()/load() see exactly the same names they saw before.
        self.numeric = bool(numeric)
        self.mag = MagnitudeLayer(self.D, self.W, rng, name="mag") if self.numeric else None
        self.num = NumericHead(self.W, rng, name="num") if self.numeric else None
        # THE POSITION-AWARE DIRECT PATH (2026-10-21). This fixes the measured cause of the word salad:
        # the answer layer sees ONLY the 41 concept values, so it cannot know WHICH token it was, only what
        # KIND. experiments/bottleneck_proof2.py measured exactly this: concepts-only 5.9% versus a
        # position-aware direct path 77.6% on a pure token-identity task (chance 2.0%).
        #
        # WHY THIS SHAPE: x is the flattened window (W*D). Multiplying it by a (W*D, rank) matrix gives, for
        # EVERY position, its own projection into the rank space, summed - so the readout is position-aware
        # without a per-position vocabulary matrix. Cost: W*D*rank + rank*V = 32*256*16 + 16*12,002 = 323,104
        # parameters at our sizes, which keeps the whole model inside the 50M cap. The naive form
        # (W*D -> V directly) would be 8,192*12,002 = 98M and is over budget, which is why it is low-rank.
        #
        # Off by default so every existing checkpoint keeps loading byte-identical.
        self.direct = bool(direct)
        self.dmode = str(direct_mode) if direct else "off"
        self.drank = int(direct_rank)
        if self.pointer:
            self.ptrW = T.Tensor(backend.to_dev(np.eye(self.D, dtype=T.current_dtype()) * 0.5),
                                 requires_grad=True, name="ptrW")
        if self.pointer_qk:
            # created HERE and not next to the flags above, because self.D does not exist yet at that point - th
            # first version crashed with "'LensNet' object has no attribute 'D'" on every load.
            eye = np.eye(self.D, dtype=T.current_dtype())
            self.Wq = T.Tensor(backend.to_dev(eye), requires_grad=True, name="Wq")
            self.Wk = T.Tensor(backend.to_dev(eye), requires_grad=True, name="Wk")
        # PRIVATE COPY PATH (2026-11-13). Freezing the SHARED pointer tensors works - +1.98 points of held-out copy, paired over five
        # seeds, t = 6.2 (docs/history/COPY-FREEZE-SEEDS5.md) - but it costs 0.73 points of language, because language is then not
        # allowed to update them. A private copy of the pointer matrices, used ONLY on copy batches, gives the copy path its own
        # parameters: language keeps and updates its own, so nothing is sacrificed. Call enable_private_pointer() once, then set
        # use_priv per batch. Off by default so every existing checkpoint loads byte-identical.
        self.priv_ptr = None
        self.use_priv = False
        self.dmix_skipped = bool(self.route and ROUTE_SKIP_DIRECT and self.direct and self.dmode == "tied")
        if self.dmix_skipped:
            # route would discard this term every step; see ROUTE_SKIP_DIRECT above
            self.dmix = None
        elif self.direct and self.dmode == "tied":
            # TIED, FULL-RANK (2026-10-21, after the low-rank version failed to move the talk test).
            # WHY: a rank-16 bottleneck cannot carry WHICH of 12,002 tokens it was - 16 numbers are far too
            # few, which is why the toy test (vocab 50, rank 8) passed while the real model did not improve.
            # Here every position mixes its own D numbers into D numbers (full rank, D=256), and the readout is
            # the model's OWN embedding matrix transposed - tied, so identity flows by construction and the
            # readout costs ZERO new parameters. Cost is W*D*D = 32*256*256 = 2,097,152 parameters.
            scale_m = (2.0 / self.D) ** 0.5
            self.dmix = T.Tensor(backend.to_dev(rng.standard_normal((self.D * self.W, self.D)).astype(np.float32) * scale_m),
                                 requires_grad=True, name="dmix")
            self.dproj = None
            self.dout = None
        elif self.direct:
            scale_d = (2.0 / (self.D * self.W)) ** 0.5
            self.dproj = T.Tensor(backend.to_dev(rng.standard_normal((self.D * self.W, self.drank)).astype(np.float32) * scale_d),
                                  requires_grad=True, name="dproj")
            scale_o = (2.0 / self.drank) ** 0.5
            self.dout = T.Tensor(backend.to_dev(rng.standard_normal((self.drank, self.V)).astype(np.float32) * scale_o),
                                 requires_grad=True, name="dout")
        else:
            self.dproj = None
            self.dout = None

    # ---------------------------------------------------------------- parameters
    def enable_norm_input(self):
        """Turn ON the RMS-norm on the concept layer's input, creating its gain.

        Lazy on purpose: the op is verified (lens/scripts/gradcheck_rmsnorm.py, 2.567e-07 relative error
        against a float64 reference) but the gain must not exist on models that were trained without it,
        or their parameter count and checkpoints would change under them.
        """
        self.norm_input = True
        self.norm_g = T.Tensor(backend.to_dev(np.ones(self.W * self.D, dtype=np.float32)),
                               requires_grad=True, name="norm.g")
        return self.norm_g

    def effective_answer_rows(self):
        """The (K, V) answer matrix that explain() and the diagnostics must use.

        In structural mode there is no free answer.W, so the rows are computed exactly as the forward builds them:
        row_c = (mean E over concept c's own word ids) @ E^T / sqrt(D) + A_c B. In the ordinary mode this is just answer.W.
        """
        if not getattr(self, "structural_answer", False):
            return backend.to_cpu(self.answer.W.data)
        E = np.asarray(backend.to_cpu(self.emb.data), dtype=np.float64)
        M = np.asarray(backend.to_cpu(self._Mmat.data), dtype=np.float64)
        rows = (M @ E) @ E.T              # the 1/sqrt(D) scale is already inside _Mmat
        if getattr(self, "ans_A", None) is not None:
            A = np.asarray(backend.to_cpu(self.ans_A.data), dtype=np.float64)
            B = np.asarray(backend.to_cpu(self.ans_B.data), dtype=np.float64)
            rows = rows + (A @ B)
        return rows

    def parameters(self):
        ps = [self.emb]
        if self.attn is not None:
            ps += self.attn.parameters()
        if getattr(self, "structural_answer", False):
            # the answer matrix is NOT a free parameter in this mode: rows are built from the concept's own word embeddings
            _extra = [self.answer.b] + ([self.ans_A, self.ans_B] if self.ans_A is not None else [])
            ps = ps + self.concept.parameters() + _extra
        else:
            ps = ps + self.concept.parameters() + self.answer.parameters()
        if self.answer2 is not None:
            ps += self.answer2.parameters()
        if self.mag is not None:
            ps += self.mag.parameters() + self.num.parameters()
        if self.pointer and not getattr(self, "idptr", False):
            ps += [self.ptrW]
        if self.pointer_qk:
            ps += [self.Wq, self.Wk]
        if getattr(self, "priv_ptr", None):
            ps += list(self.priv_ptr.values())
        if self.ptrgate is not None:
            ps += [self.ptrgate]
        if self.conf_gate:
            ps += [self.Wg, self.bg]
        if self.amp_gate:
            ps += [self.kamp]
        if self.pemb is not None:
            ps += [self.pemb]
        if self.direct and self.dmode == "tied" and getattr(self, "dmix", None) is not None:
            ps += [self.dmix]
        elif self.direct and self.dmode != "tied":
            ps += [self.dproj, self.dout]
        if getattr(self, "norm_g", None) is not None:
            ps += [self.norm_g]
        return ps

    def enable_private_pointer(self):
        """Give the copy path its OWN pointer matrices, copied from the current ones.

        They are listed in parameters() so the optimiser updates them, but forward() only uses them when use_priv is True - set that
        per batch (copy batches True, language batches False). Language gradients therefore never touch them.
        """
        d = {}
        if self.pointer and not getattr(self, "idptr", False):
            d["ptrW"] = T.Tensor(np.array(backend.to_cpu(self.ptrW.data), copy=True), requires_grad=True, name="ptrW_priv")
            d["ptrW"].data = backend.to_dev(d["ptrW"].data)
        if self.pointer_qk:
            d["Wq"] = T.Tensor(np.array(backend.to_cpu(self.Wq.data), copy=True), requires_grad=True, name="Wq_priv")
            d["Wq"].data = backend.to_dev(d["Wq"].data)
            d["Wk"] = T.Tensor(np.array(backend.to_cpu(self.Wk.data), copy=True), requires_grad=True, name="Wk_priv")
            d["Wk"].data = backend.to_dev(d["Wk"].data)
        self.priv_ptr = d or None
        return self.priv_ptr

    # ---------------------------------------------------------------- forward
    def forward(self, ids, mag=None, magmask=None):
        # route state is per-call. Leaving it on the object let a stale base from one call pair with a missing gate in
        # the next, which crashed the first route-gate launch with "'NoneType' object has no attribute 'data'".
        self._route_base = None
        self._route_gate = None
        ids = np.asarray(ids)
        if ids.ndim == 1:
            ids = ids[None, :]
        if ids.shape[1] != self.W:
            raise ValueError(f"windows must be {self.W} tokens wide, got {ids.shape[1]}")
        E_ids = np.asarray(ids)
        x = T.embedding(self.emb, E_ids, self.W, self.D)
        if self.attn is not None:
            x = self.attn(x)
        if getattr(self, "norm_input", False):
            # RMS-norm on the flattenembedding before the concept layer (opt-in, 2026-12-04). The concept
            # layer's input scale varies window to window, so without this the first layer's effective
            # learning rate wanders. Adds W*D gain parameters and nothing else; the concept layer and the
            # answer layer are unchanged, so explain() still reads concepts only.
            x = T.rmsnorm(x, self.norm_g)
        h = T.sigmoid(self.concept(x))
        if getattr(self, "structural_answer", False):
            # row_c = (mean E over own words) @ E^T / sqrt(D) + A_c B   (A zero-init, so step 0 is pure structural)
            _proto = T.matmul(self._Mmat, self.emb)   # the 1/sqrt(D) scale is folded into _Mmat
            _rows = T.matmul(_proto, T.transpose(self.emb))
            if self.ans_A is not None:
                _rows = T.add(_rows, T.matmul(self.ans_A, self.ans_B))
            logits = T.add(T.matmul(h, _rows), self.answer.b)
        else:
            logits = self.answer(h)
        if self.pointer:
            # READABLE POINTER: score every position against the last position, softmax, copy the pick.
            n = len(E_ids)
            if self.pemb is not None:
                x3 = T.reshape(T.embedding(self.pemb, E_ids, self.W, self.D), (n, self.W, self.D))
                q = T.reshape(T.embedding(self.pemb, E_ids[:, -1:], 1, self.D), (n, 1, self.D))
            else:
                x3 = T.reshape(x, (n, self.W, self.D))
                q = T.reshape(T.embedding(self.emb, E_ids[:, -1:], 1, self.D), (n, 1, self.D))
            if self.pointer_qk:
                # scores[n,t] = (E_t Wk) . (q_n Wq): both what to look FOR and what to look AT are learned.
                # Our matmul is 2D only (it raises on 3D), so the window is flattened for the projections and
                # reshaped back - the same arithmetic, done with an op that exists.
                # private copy path: on a COPY batch the pointer uses its own matrices, so language batches can never move them
                Wk_eff = self.priv_ptr["Wk"] if (self.use_priv and self.priv_ptr and "Wk" in self.priv_ptr) else self.Wk
                Wq_eff = self.priv_ptr["Wq"] if (self.use_priv and self.priv_ptr and "Wq" in self.priv_ptr) else self.Wq
                Ek = T.reshape(T.matmul(T.reshape(x3, (n * self.W, self.D)), Wk_eff), (n, self.W, self.D))
                qw = T.reshape(T.matmul(T.reshape(q, (n, self.D)), Wq_eff), (n, 1, self.D))
                scores = T.reshape(T.bmm3(Ek, qw, trans_b=True), (n, self.W))
            else:
                scores = T.reshape(T.bmm3(x3, q, trans_b=True), (n, self.W))
            self.last_alpha = T.softmax_rows(scores)
            ptr = T.reshape(T.bmm3(T.reshape(self.last_alpha, (n, 1, self.W)), x3), (n, self.D))
            out_table = self.pemb if self.pemb is not None else self.emb
            if self.idptr:
                logits_ptr = T.matmul(ptr, T.transpose(out_table))
            else:
                ptrW_eff = self.priv_ptr["ptrW"] if (self.use_priv and self.priv_ptr and "ptrW" in self.priv_ptr) else self.ptrW
                logits_ptr = T.matmul(T.matmul(ptr, ptrW_eff), T.transpose(out_table))
            if self.conf_gate:
                # alpha_max is read off the pointer as a number. The max is not differentiable and is deliberately
                # treated as a constant: the gate's own two parameters (Wg, bg) still receive gradient through the
                # matmul below, which is what lets the network LEARN how much sharpness to trust.
                amax_np = np.asarray(backend.to_cpu(self.last_alpha.data), dtype=np.float32).max(axis=1)
                ct = T.Tensor(backend.to_dev(amax_np.reshape(-1, 1)), requires_grad=False)
                gate = T.sigmoid(T.add(T.matmul(ct, self.Wg), self.bg))
                if self.kamp is not None:
                    # gate in (1, 1+K): 1 means "unchanged", above 1 means amplified
                    K = T.add(T.relu(self.kamp), T.Tensor(backend.to_dev(np.asarray([1.0], dtype=T.current_dtype())),
                                                          requires_grad=False))
                    # the constant must match gate's shape (n,1): add() requires equal shapes, and a (1,1)
                    # constant against an (n,1) gate raised on the first launch of this arm
                    ones_n = T.Tensor(backend.to_dev(np.ones((n, 1), dtype=T.current_dtype())), requires_grad=False)
                    gate = T.add(ones_n, T.scale_cols(gate, K))
                logits_ptr = T.scale_rows(logits_ptr, T.reshape(gate, (n,)))
            if self.ptrgate is not None:
                logits_ptr = T.scale_cols(logits_ptr, self.ptrgate)
            logits_pointer = logits_ptr
            if not self.route:
                logits = T.add(logits, logits_ptr)
            else:
                # keep both readouts apart; they are mixed at the END of forward(), after every other pathway has
                # contributed, so nothing can be added back on top of the switch
                self._route_base = logits
                self._route_gate = gate if self.conf_gate else None
        if self.direct and self.dmode == "tied" and getattr(self, "dmix", None) is not None:
            # full-rank per-position mix, then the TIED readout: logits += relu(x @ dmix) @ E^T
            hmix = T.relu(T.matmul(x, self.dmix))
            copylog = T.matmul(hmix, T.transpose(self.emb))
            if self.sym_mask is not None:
                copylog = T.mask_last(copylog, self.sym_mask)     # the copier may not echo punctuation
            logits = T.add(logits, copylog)
            # exposed so the copy-pressure penalty can measure how much probability the echo puts on tokens
            # that are already visible (docs/COPY-ECHO.md: measured 30.8-48.4% against 7-9% justified by
            # frequency, and it grows with training).
            copy_out = copylog
            if ROUTE_INCLUDES_DIRECT and self.route:
                # the fix: the switch now chooses between (main + direct) and the pointer readout
                self._route_base = logits
        elif self.direct and self.dmode != "tied":
            # low-rank position-aware path (kept for comparison; measured NOT sufficient at rank 16)
            logits = T.add(logits, T.matmul(T.relu(T.matmul(x, self.dproj)), self.dout))
        # POINTER-ONLY is applied HERE, after every pathway has contributed. It used to be applied in the middle of
        # forward(), immediately after the pointer block - and the old dmix copy path is added AFTER that block, so its
        # contribution was silently added back on top. Measured consequence: the "pointer only" arm reported 0.7%
        # held-out copying while the SAME checkpoint computed through the pointer alone scores 58.0%, and the model's own
        # forward disagreed with a hand-computed pointer on identical items (0.7% vs 58.0%). The switch was a no-op.
        if self.route and getattr(self, "_route_base", None) is not None and getattr(self, "_route_gate", None) is not None:
            g1 = T.reshape(self._route_gate, (n,))
            neg = T.scale_cols(self._route_gate, T.Tensor(backend.to_dev(np.asarray([-1.0], dtype=T.current_dtype())),
                                                          requires_grad=False))
            one_minus = T.add(T.Tensor(backend.to_dev(np.ones((n, 1), dtype=T.current_dtype())), requires_grad=False), neg)
            logits = T.add(T.scale_rows(self._route_base, T.reshape(one_minus, (n,))),
                           T.scale_rows(logits_pointer, g1))
            self._route_base = None
            self._route_gate = None
        if self.pointer and self.pointer_only:
            logits = logits_pointer
        out = {"concepts": h, "logits": logits, "window_input": x, "pointer_alpha": self.last_alpha,
               "copy_logits": copy_out if (self.direct and self.dmode == "tied" and getattr(self, "dmix", None) is not None) else None}
        if self.answer2 is not None:
            out["logits2"] = self.answer2(h)
        if self.mag is not None:
            if mag is None:
                raise ValueError("this model has the numeric path ON (numeric=True) but no magnitude "
                                 "channel was passed: the numbers ARE the input, there is no way to "
                                 "recover them from the token ids of a vocabulary that never saw them.")
            m = np.asarray(mag, dtype=T.current_dtype()).reshape(E_ids.shape)
            if magmask is None:
                # fall back to "value != 0" and SAY so: with this mask a token "0" would be treated as a
                # non-number, which is exactly the memorisation path the mask exists to close.
                keep_np = (m != 0.0).astype(T.current_dtype())
            else:
                keep_np = np.asarray(magmask, dtype=T.current_dtype()).reshape(E_ids.shape)
            out["magnitudes"] = self.mag(x, T.Tensor(backend.to_dev(m)),
                                         keep=T.Tensor(backend.to_dev(keep_np)))
            out["num"] = self.num(out["magnitudes"])
        return out

    def forward_arrays(self, ids, mag=None, magmask=None):
        """Just the numbers, on the HOST. For evaluation, explanation, and logging.

        Everything crossing this boundary comes back to NumPy, so `explain()`, the audit, and any
        printed number never accidentally mix a cupy array with a numpy one -- which cupy refuses
        with a confusing "Unsupported type <class 'numpy.ndarray'>".
        """
        out = self.forward(np.asarray(ids), mag=mag, magmask=magmask)
        res = {"concepts": backend.to_cpu(out["concepts"].data),
               "logits": backend.to_cpu(out["logits"].data)}
        if "num" in out:
            res["magnitudes"] = backend.to_cpu(out["magnitudes"].data)
            res["num"] = backend.to_cpu(out["num"].data)
        return res

    # ---------------------------------------------------------------- loss
    def loss(self, ids, y, use_concept_loss=True, soft_concepts="off", weights=None, y2=None,
             mag=None, ynum=None, lam_num=1.0, magmask=None, ynum_mask=None, concept_ids=None,
             lam_copy=0.0, copy_winmask=None):
        """Cross-entropy on the next token, plus the auxiliary concept loss.

        `weights` (optional, one value per sample) re-weights each sample's CE term. Used for
        ASSISTANT-ONLY training: weight 1 on targets that are the assistant's own words, 0 on the
        user's, so the model stops spending capacity learning to re-predict the human's text.
        None means every sample counts equally -- the original behaviour, unchanged.

        `soft_concepts` selects the concept target and loss:
          "off"  -- hard 0/1 targets, balanced BCE. The original.
          "mse"  -- graded targets, squared error. SCORED 0/9 CONCEPTS: squared error on a rare
                    target optimises to the MEAN, so every neuron sat near zero and never fired.
                    It scored the best language numbers of any arm (ppl 99.313, acc 30.03%) for
                    exactly that reason -- a constant concept layer is hardly a bottleneck, which
                    is the trap rather than a win.
          "bce"  -- graded targets, LOG loss. The soft label cannot collapse to the mean because
                    the gradient stays large while the neuron is wrong, so a rare concept keeps
                    being pushed toward firing.
        """
        out = self.forward(ids, mag=mag, magmask=magmask)
        logits = out["logits"]
        ce = T.softmax_ce(logits, y, sample_weights=weights)

        parts = {"ce": float(backend.to_cpu(ce.data))}
        total = ce

        # COPY-PRESSURE TERM (2026-11-10). Measured problem: the copy path puts 30.8-48.4% of its probability
        # on tokens already visible in the window, where frequency justifies 7-9%, and the rate GROWS with
        # training - the 6-epoch model scored best and echoed the previous token 61.5% of the time
        # (docs/COPY-ECHO.md). The symbol mask proved that banning one token class only relocates the loop
        # (docs/SYMBOL-MASK-VERDICT.md), so this penalises the ECHO itself: mean probability mass the copy path
        # places on the tokens it can already see. lam_copy=0 (default) leaves every existing caller unchanged.
        if lam_copy > 0 and copy_winmask is not None and out.get("copy_logits") is not None:
            cm = np.asarray(copy_winmask, dtype=np.int64)
            wv = (cm != 0).astype(np.float32)          # windows are left-padded with 0, which is not a token here
            cp = T.copy_pressure(T.softmax_rows(out["copy_logits"]), cm, weight=wv)
            parts["copy_pressure"] = float(backend.to_cpu(cp.data))
            parts["copy_weight"] = float(lam_copy)
            total = T.add(total, T.mul(cp, T.Tensor(np.asarray(lam_copy, dtype=T.current_dtype()))))

        # THE NUMERIC TERM (2026-10-20): the answer as a QUANTITY, beside the token classifier. This is
        # the half of the numeric path that can answer 27 when 27 was never a training label. It only
        # exists when the caller supplies a numeric target - the chat corpus has none, and the term is
        # then simply absent rather than being quietly trained on a made-up target.
        # (CORRECTION 2026-10-20 18:0x: the chat corpus DOES have one, and it is not made up - the value
        # of the very token the classifier is asked to predict. See lens.numeric.numeric_targets and
        # lens/runs/NUMERIC-CHAT-PREDICTIONS.txt. The sentence above is kept and corrected rather than
        # rewritten, and the rule it protects is unchanged: no target, no term.)
        #
        # `ynum_mask` (optional, one value per sample) restricts the numeric error to the samples that HAVE
        # a numeric target and divides by that mask's own total, so the ~96% of chat windows with no
        # numeric target get no gradient instead of teaching the head to predict 0.
        if self.num is not None and ynum is not None:
            nm = num_mse(out["num"], ynum, mask=ynum_mask)
            parts["num_mse"] = float(backend.to_cpu(nm.data))
            parts["num_weight"] = float(lam_num)
            total = T.add(total, T.mul(nm, T.Tensor(np.asarray(lam_num, dtype=T.current_dtype()))))

        # SECOND-TOKEN TERM (mtp=2). Both heads read the same concept representation, so the model must
        # encode information that stays useful two steps ahead, not just for the immediate next word.
        if self.answer2 is not None and y2 is not None:
            ce2 = T.softmax_ce(out["logits2"], y2, sample_weights=weights)
            parts["ce2"] = float(backend.to_cpu(ce2.data))
            # explicit ops only: this engine has no operator overloading, so the weight is a constant
            # tensor and the terms are combined with T.mul / T.add, exactly like the concept terms below
            w2 = T.Tensor(np.asarray(self.lam_mtp, dtype=T.current_dtype()))
            total = T.add(total, T.mul(ce2, w2))

        # CORRECTION-NORM PENALTY (2026-11-16): keep the learned correction from swamping the structural term.
        if float(getattr(self, "lam_corr_norm", 0.0)) > 0.0 and getattr(self, "structural_answer", False) \
                and getattr(self, "ans_A", None) is not None:
            _corr = T.matmul(self.ans_A, self.ans_B)                     # (K, V)
            _energy = T.sum_all(T.mul(_corr, _corr))                     # scalar sum of squares
            _w = np.asarray(self.lam_corr_norm / float(max(1, self.K)), dtype=T.current_dtype())
            total = T.add(total, T.mul(_energy, T.Tensor(_w)))
            parts["corr_norm"] = float(backend.to_cpu(_energy.data)) * float(_w)

        # OUTPUT-SIDE CONCEPT SUPERVISION (2026-11-16) - see the constructor comment and docs/history/LOOK-INSIDE-INOUT.md.
        #   L = mean_k [ logsumexp(W[k,:]) - logsumexp(W[k, own_k]) ]
        #   dL/dW[k,j] = ( softmax(W[k,:])[j] - restricted_softmax(W[k, own_k])[j] ) / K_used
        # Derivation and finite-difference verification: tools/output_concept_penalty.py (max abs error 3.7e-10; one gradient step
        # raises own-word mass 0.1207 -> 0.1237). Verified BEFORE this op was wired into any arm.
        if float(getattr(self, "lam_answer_content", 0.0)) > 0.0:
            _own = [np.asarray(getattr(c, "ids", []), dtype=np.int64) for c in self.concepts]
            if not any(len(o) for o in _own):
                # A penalty that silently does nothing is a lie, not a setting.
                raise RuntimeError("lam_answer_content > 0 but no concept carries token ids: refusing to run")
            _W = np.asarray(backend.to_cpu(self.answer.W.data), dtype=np.float64)
            _g = np.zeros_like(_W)
            _vals, _used = [], 0
            for _k in range(_W.shape[0]):
                _ids = _own[_k] if _k < len(_own) else np.array([], dtype=np.int64)
                if _ids.size == 0:
                    continue
                _used += 1
                _row = _W[_k]
                _m = _row.max(); _q = np.exp(_row - _m); _q /= _q.sum()
                _z = _row[_ids]; _mz = _z.max(); _r = np.exp(_z - _mz); _r /= _r.sum()
                _vals.append(float((_m + np.log(np.exp(_row - _m).sum())) - (_mz + np.log(np.exp(_z - _mz).sum()))))
                _g[_k] = _q
                _g[_k, _ids] -= _r
            _val = float(np.mean(_vals)) if _vals else 0.0
            if _used:
                _g /= _used
            _aux = T.Tensor(backend.to_dev(np.asarray(_val, dtype=T.current_dtype())),
                            requires_grad=self.answer.W.requires_grad, _parents=(self.answer.W,), _op="answer_content",
                            _saved={"g": backend.to_dev(_g.astype(T.current_dtype()))})
            total = T.add(total, T.mul(_aux, T.Tensor(np.asarray(self.lam_answer_content, dtype=T.current_dtype()))))
            parts["answer_content"] = _val

        if self.lam_concept > 0 and use_concept_loss:
            # `concept_ids` (2026-10-25 self-wake): the window whose CONCEPT LABELS are the target. Defaults to
            # `ids`, so every existing caller is unchanged. The self-context (exposure-bias) trainer passes the
            # ORIGINAL window here while its CE term sees the rolled-in one, so that lever changes the CE input
            # only and does NOT silently re-aim the concept objective at the model's own generated text.
            ids_c = np.asarray(ids if concept_ids is None else concept_ids)
            # NEXT-TOKEN CONCEPT SUPERVISION (2026-11-16). With concept_target="next" a concept is labelled 1 only when one of its OWN
            # words is the token being PREDICTED, so the concept's input detector and its answer row finally share one job. The evidence for
            # trying this rather than another row-level fix (docs/history/LOOK-INSIDE-INOUT.md): the input side detects its name at AUROC
            # 0.9997-0.9999 while the row holds 0.08% of its own words, and the two sides are decoupled at rank correlation -0.307.
            _ctm = str(getattr(self, "concept_target", "window"))
            _src = (np.asarray(y).reshape(-1)[:, None] if _ctm == "next" else ids_c)
            h = out["concepts"]
            hd = backend.to_cpu(h.data)
            if float(getattr(self, "lam_decorr", 0.0)) > 0.0:
                # P = sum_{i != j} G_ij^2 with G = Ac^T Ac / n, Ac = A - mean_batch(A).
                # Analytic gradient (derived and numerically checked in tools/decorr_penalty.py):
                #   dP/dAc = (4/n) Ac @ offdiag(G) ; dP/dA = center_batch(dP/dAc)
                _A = np.asarray(hd, dtype=np.float64)
                _n = max(1, int(_A.shape[0]))
                _Ac = _A - _A.mean(axis=0, keepdims=True)
                _G = (_Ac.T @ _Ac) / _n
                _off = _G - np.diag(np.diag(_G))
                _dval = float((_off * _off).sum())
                _dg = (4.0 / _n) * (_Ac @ _off)
                _dg = (_dg - _dg.mean(axis=0, keepdims=True)).astype(T.current_dtype())
                _aux = T.Tensor(backend.to_dev(np.asarray(_dval, dtype=T.current_dtype())),
                                requires_grad=h.requires_grad, _parents=(h,), _op="concept_decorr",
                                _saved={"g": backend.to_dev(_dg)})
                total = T.add(total, T.mul(_aux, T.Tensor(np.asarray(self.lam_decorr, dtype=T.current_dtype()))))
                parts["concept_decorr"] = _dval
            eps = 1e-7
            if soft_concepts == "mse":
                # GRADED target: the fraction of the window occupied by this concept's tokens.
                # A window with three speech verbs scores 3/8, not 1.0 -- so the neuron can learn
                # "a little" vs "a lot" instead of only "yes" vs "no".
                #
                # THIS FAILED, and the reason is worth keeping. Squared error on a RARE target has
                # its optimum at the MEAN. Most windows contain no speech words, so the cheapest
                # thing for every neuron was to sit near zero and never fire: the run scored 0/9
                # concepts. MSE quietly turned all nine into constants. It did help the language
                # model (ppl 99.313, acc 30.03%, both the best of any arm) because a constant
                # concept layer is barely a bottleneck at all -- which is the trap, not a win.
                ids_arr = _src
                tgt = np.stack(
                    [(np.isin(ids_arr, c.ids).sum(axis=1) / ids_arr.shape[1]) for c in self.concepts],
                    axis=1).astype(T.current_dtype())
                w = self.pos_weight[None, :]
                err = w * (hd - tgt) ** 2
                aux_val = float(err.mean())
                aux = T.Tensor(backend.to_dev(np.asarray(aux_val, dtype=T.current_dtype())),
                               requires_grad=h.requires_grad, _parents=(h,), _op="concept_mse",
                               _saved={"hd": h.data, "tgt": backend.to_dev(tgt),
                                       "w": backend.to_dev(w), "n": err.size})
                total = T.add(total, T.mul(aux, T.Tensor(np.asarray(self.lam_concept, dtype=T.current_dtype()))))
                parts["concept_mse"] = aux_val
                parts["concept_weight"] = float(self.lam_concept)
            else:
                # GRADED target with the LOG loss: the same soft label as the MSE branch, but the
                # BCE cannot collapse to the mean. Its gradient stays large while the neuron is
                # wrong, so a rare concept keeps being pushed toward firing.
                # `soft_concepts == "bce"` uses the graded fraction; anything else uses the hard 0/1.
                if soft_concepts == "bce":
                    ids_arr = _src
                    tgt = np.stack(
                        [(np.isin(ids_arr, c.ids).sum(axis=1) / ids_arr.shape[1])
                         for c in self.concepts], axis=1).astype(T.current_dtype())
                else:
                    tgt = np.stack([c.labels(_src) for c in self.concepts],
                                   axis=1).astype(T.current_dtype())
                # balanced BCE: the positive weight is APPLIED, and it is in the formula here
                w = self.pos_weight[None, :]
                bce = -(w * tgt * np.log(hd + eps) + (1.0 - tgt) * np.log(1.0 - hd + eps))
                aux_val = float(bce.mean())
                aux = T.Tensor(backend.to_dev(np.asarray(aux_val, dtype=T.current_dtype())),
                               requires_grad=h.requires_grad, _parents=(h,), _op="concept_bce",
                               _saved={"hd": h.data, "tgt": backend.to_dev(tgt),
                                       "w": backend.to_dev(w), "n": bce.size})
                total = T.add(total, T.mul(aux, T.Tensor(np.asarray(self.lam_concept, dtype=T.current_dtype()))))
                parts["concept_aux"] = aux_val
                parts["concept_weight"] = float(self.lam_concept)

        if self.lam_act > 0:
            h = out["concepts"]
            sp = T.Tensor(backend.xp.abs(h.data).mean(), requires_grad=h.requires_grad,
                          _parents=(h,), _op="l1_act", _saved={"n": h.data.size})
            total = T.add(total, T.mul(sp, T.Tensor(np.asarray(self.lam_act, dtype=T.current_dtype()))))
            parts["sparsity_act"] = float(backend.to_cpu(sp.data))
        return total, parts


# the backward for the concept losses, registered on the shared op table
def _bw_concept_bce(out, parents, saved, grad):
    """Exact gradient of the weighted BCE that the forward actually computes.

    FORWARD (model.py / vision.py):  bce = -(w*t*log(h+eps) + (1-t)*log(1-h+eps)) ; aux = mean(bce)
    so                               d aux/d h = [ -w*t/(h+eps) + (1-t)/(1-h+eps) ] / n

    THE BUG THIS REPLACES (found 2026-10-10 by the numeric gradient check): the old formula was
        dh = w * (h - t) / (h * (1 - h))
    which equals the true gradient ONLY when w == 1. Expanding at t=0 it gives w/(1-h) where the
    truth is 1/(1-h) -- wrong by a factor of w. `pos_weight` is (1-support)/support, so it is 1 only
    for support=0.5. Every concept with a different support trained against a mis-scaled gradient:
    a concept with support 0.02 has w=49, so its ABSENT side was pushed 49x too hard, and a concept
    with support 0.9 has w=0.111. The check missed it for months because the test concepts were
    built with support=0.5, which makes w=1 and hides the error exactly. The gradient check now
    includes a non-0.5 support for this reason.
    """
    h = parents[0]
    if not h.requires_grad:
        return
    hd, tgt, w = saved["hd"], saved["tgt"], saved["w"]
    eps = 1e-7
    dh = (-w * tgt / (hd + eps) + (1.0 - tgt) / (1.0 - hd + eps)) / saved["n"]
    T._accumulate(h, dh * T._scalar(grad))


def _bw_concept_mse(out, parents, saved, grad):
    """Gradient of the weighted squared error: d/dh [ w * (h - t)^2 ] = 2 w (h - t)."""
    h = parents[0]
    if not h.requires_grad:
        return
    hd, tgt, w = saved["hd"], saved["tgt"], saved["w"]
    dh = (2.0 * w * (hd - tgt)) / saved["n"]
    T._accumulate(h, dh * T._scalar(grad))


def _bw_l1_act(out, parents, saved, grad):
    h = parents[0]
    if not h.requires_grad:
        return
    T._accumulate(h, backend.xp.sign(h.data) / saved["n"] * T._scalar(grad))


T.OPS["concept_bce"] = _bw_concept_bce
T.OPS["concept_mse"] = _bw_concept_mse
def _bw_concept_decorr(out, parents, saved, grad):
    """Gradient of the off-diagonal decorrelation penalty w.r.t. the concept activations.

    The derivative is taken through the batch centring, which is why the stored analytic gradient is already centred again.
    Derivation and numerical verification: tools/decorr_penalty.py (max abs error 1.3e-10 random, 1.0e-9 on a deliberately
    correlated case). Verified BEFORE this op was wired into any training arm.
    """
    h = parents[0]
    if not h.requires_grad:
        return
    T._accumulate(h, saved["g"] * T._scalar(grad))


T.OPS["concept_decorr"] = _bw_concept_decorr


def _bw_answer_content(out, parents, saved, grad):
    """Gradient of the output-side concept penalty w.r.t. the answer matrix.

    The numerator is (softmax of the whole row - restricted softmax of the concept's own ids), divided by the number of concepts that
    actually carry ids. Derivation and numerical verification: tools/output_concept_penalty.py - max abs error 3.7e-10 against finite
    differences, and one gradient step raises own-word mass from 0.1207 to 0.1237 on the test matrix. Verified BEFORE this op was wired
    into any training arm, which is the rule for every new loss term in this project.
    """
    Wm = parents[0]
    if not Wm.requires_grad:
        return
    T._accumulate(Wm, saved["g"] * T._scalar(grad))


T.OPS["answer_content"] = _bw_answer_content
T.OPS["l1_act"] = _bw_l1_act


def forward_arrays(net, ids):
    """Module-level helper so concepts.py does not have to import the class."""
    return net.forward_arrays(ids)
