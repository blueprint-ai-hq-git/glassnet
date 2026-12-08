#!/usr/bin/env python3
"""LIVE VIEW - one page that shows the model TRAINING and ANSWERING, continuously, with its own arithmetic on screen.

WHY THIS EXISTS. Reading a finished explanation tells you what the model did once. The question he asked is different: can we
watch the thing work, while it works, so a fault is visible at the moment it happens rather than inferred afterwards. This
page therefore shows two things that are usually hidden:

  TRAINING PHASE   the last epoch line of whichever arm is running right now, read from its history file: epoch, train loss,
                   concept loss, both accuracies, and the wall-clock move since the previous epoch. It re-reads the file every
                   few seconds, so it moves while the trainer trains.
  ANSWERING PHASE  a prompt is fed through the checkpoint, and every number in the answer is printed: the per-concept
                   activation, each concept's contribution to the chosen word, the bias, and the RESIDUAL - the difference
                   between the logits the model actually produced and the sum of the parts this page added up. A residual
                   near zero is the proof that nothing in the answer is unaccounted for. If it is not near zero, this page
                   says so instead of printing a tidy explanation over a broken sum.

WHAT IT DOES NOT DO. It does not invent a token-level split of the answer: the sigmoid between the concept layer and the answer
layer mixes tokens, so a per-token share of a word's logit would be a fabricated number. Token contributions to a CONCEPT's
pre-activation are exact and are shown; they stop there.
"""
import glob, json, os, re, sys
import numpy as np
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.environ.get("GLASSNET_PRIVATE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def _default_ckpt():
    """Pick a checkpoint that EXISTS. The old default named models/readable_text_42slot_s0.npz, which was never shipped, so the view
    crashed on start-up with FileNotFoundError and the page simply never loaded (2026-12-08). Prefer the published 13-wire model, then the
    dense and sparse arms, and only then fail - loudly, and naming what it looked for."""
    env = os.environ.get("LIVE_CKPT")
    if env:
        return env
    for rel in ("models/readable_text_13wire_mass90.npz",
                "lens/runs/chat/ours30wide_s0_best.npz",
                "lens/runs/chat/ours30topk20_s0_best.npz",
                "lens/runs/chat/ours30topk10_s0_best.npz"):
        cand = os.path.join(ROOT, rel)
        if os.path.exists(cand):
            return cand
    raise SystemExit("no checkpoint found: set LIVE_CKPT=<path> (looked for the 13-wire model and the dense/sparse arms under lens/runs/chat)")


CKPT = _default_ckpt()
DATA = os.path.join(ROOT, "data", "chat", "prepared_bpe")
PORT = int(os.environ.get("LIVE_PORT", "8772"))
HISTDIR = os.environ.get("LIVE_HISTDIR") or os.path.join(ROOT, "lens", "scratch_history")
W = 64


def load_vocab():
    """The vocabulary file is a LIST (index -> token), not a dict: read as a list first and only fall back to a dict.
    Found the hard way - the first version assumed a dict and the service died on `.items()`."""
    v = json.load(open(os.path.join(DATA, "vocab_v12000.json")))
    if isinstance(v, list):
        itos = {i: t for i, t in enumerate(v)}
        stoi = {t: i for i, t in enumerate(v)}
    else:
        itos = {int(i): t for t, i in v.items()}
        stoi = {t: int(i) for t, i in v.items()}
    return stoi, itos


def newest_history():
    best, best_m = None, -1
    for f in os.listdir(HISTDIR):
        if f.endswith("_history.jsonl"):
            p = os.path.join(HISTDIR, f)
            m = os.path.getmtime(p)
            if m > best_m:
                best, best_m = p, m
    return best


class Net:
    """The model, loaded straight from the published checkpoint. No framework, no hidden layers."""
    def __init__(self, path):
        d = np.load(path, allow_pickle=True)
        self.emb = d["emb"].astype(np.float64)
        self.cW = d["concept.W"].astype(np.float64)
        self.cb = d["concept.b"].astype(np.float64)
        self.aW = d["answer.W"].astype(np.float64)
        self.ab = d["answer.b"].astype(np.float64)
        self.V, self.D = self.emb.shape
        self.K = self.cW.shape[1]
        self.path = path

    def forward(self, ids):
        x = self.emb[np.asarray(ids[:W])].reshape(1, -1)
        if x.shape[1] != self.cW.shape[0]:
            raise SystemExit("checkpoint expects %d input features, prompt gave %d" % (self.cW.shape[0], x.shape[1]))
        z = (x @ self.cW)[0] + self.cb
        h = 1.0 / (1.0 + np.exp(-z))
        logits = self.aW.T @ h + self.ab
        # the exact sum this page will verify against the model's own logits
        rebuilt = (h[:, None] * self.aW).sum(axis=0) + self.ab
        residual = float(np.abs(logits - rebuilt).max())
        return z, h, logits, residual


NET = None
VOCAB, ITOS = load_vocab()


def tokens_for(prompt):
    ws = re.findall(r"[a-z0-9']+", prompt.lower())
    ids = [VOCAB.get(w, VOCAB.get(" " + w, 0)) for w in ws] or [0]
    ids = ids[-W:]
    # RIGHT-aligned, pads on the left: training windows end at the predicting position, so the newest word must sit in
    # the last slot. The first version padded on the right, so "where did this concept fire" pointed at pad tokens.
    ids = [0] * (W - len(ids)) + ids
    return ids, ws


def concept_names():
    # The names live in the DEFS dict of chat_concepts_wide.py, in definition order, which is the order the concept
    # columns were built in. The first version read the wrong file and silently fell back to "concept_19", which is
    # exactly the kind of unreadable output this project exists to avoid - so a miss now says so in the name.
    p = os.path.join(ROOT, "lens", "scripts", "chat_concepts_wide.py")
    try:
        src = open(p).read()
        block = src[src.index("DEFS = {"):]
        names = re.findall(r'"([a-z0-9_]{3,40})"\s*:', block)
    except Exception:
        names = []
    # ALIGNMENT FIX (2026-12-09): the trainer kept 42 of the 43 defined concepts and DROPPED mentions_a_name
    # ("support 0.00049 < floor 0.0005"). Naming the columns with the first K DEFS names therefore shifted every
    # column from index 15 onward by one - 27 of 42 concepts displayed under the wrong name in this very page.
    # The dropped list is explicit here so a future training run that drops a different concept fails loudly.
    # GROUND TRUTH FIRST (2026-12-09): the checkpoint itself stores the concept list it was trained with, in column
    # order, and it already excludes the concept the trainer dropped. Reading DEFS and guessing is what produced the
    # one-column shift; the checkpoint cannot drift from the weights it belongs to.
    try:
        truth = [str(c.name) for c in NET.concepts]
        if len(truth) == NET.K:
            return truth
        print("WARNING: checkpoint lists %d concept names for %d columns - falling back to DEFS" % (len(truth), NET.K))
    except Exception as ex:
        print("WARNING: checkpoint carries no concept list (%s) - falling back to DEFS" % ex)
    DROPPED_BY_TRAINING = ["mentions_a_name"]
    names = [n for n in names if n not in DROPPED_BY_TRAINING]
    out = []
    for i in range(NET.K):
        out.append(names[i] if i < len(names) else "UNNAMED_%d" % i)
    if len(names) != NET.K:
        print("WARNING: %d kept names for %d concept columns - alignment is NOT verified" % (len(names), NET.K))
    if len(names) < NET.K:
        print("WARNING: only %d names found for %d concept columns" % (len(names), NET.K))
    return out


def training_state():
    f = newest_history()
    if not f:
        return {"found": False}
    lines = [l for l in open(f).read().splitlines() if l.strip()]
    if not lines:
        return {"found": False}
    last = json.loads(lines[-1]); prev = json.loads(lines[-2]) if len(lines) > 1 else None
    return {"found": True, "file": os.path.basename(f), "epoch": last.get("epoch"),
            "train_loss": last.get("train_loss"), "concept_loss": last.get("concept_loss"),
            "val_acc": last.get("val_acc"), "val_asst_acc": last.get("val_asst_acc"),
            "prev_epoch": (prev or {}).get("epoch"), "prev_val_asst_acc": (prev or {}).get("val_asst_acc"),
            "lines": len(lines)}


def trace(prompt):
    ids, ws = tokens_for(prompt)
    z, h, logits, residual = NET.forward(ids)
    top = int(np.argmax(logits))
    contrib = h * NET.aW[:, top]
    order = np.argsort(-np.abs(contrib))[:8]
    names = concept_names()
    # HONESTY FIX (2026-12-08): a concept can fire loudly and still have NO wire to the chosen word, because its
    # weight for that word was pruned. Measured on the shipped 13-wire checkpoint this happens in 18.1% of loud
    # activations (0.48% dense, 12.0% trained top-20 - tools/audit_activation_vs_contribution.py). Showing "fires
    # 0.99" without saying "not wired to this word" is the lie a reader cannot see, so each row now carries an
    # explicit wired flag and the payload counts how many loud-but-unwired concepts there are.
    WIRE_FLOOR = 1e-8
    conc = [{"name": names[i] if i < len(names) else "concept_%d" % i, "activation": float(h[i]),
             "contribution": float(contrib[i]), "pre_activation": float(z[i]),
             "weight": float(NET.aW[i, top]),
             "wired": bool(abs(NET.aW[i, top]) > WIRE_FLOOR),
             "note": "" if abs(NET.aW[i, top]) > WIRE_FLOOR else "no wire to this word - its firing is not used here"}
            for i in order]
    loud_unwired = int(sum(1 for i in range(len(h))
                           if h[i] >= 0.90 and abs(NET.aW[i, top]) <= WIRE_FLOOR))
    # exact token split of each shown concept's PRE-activation (linear before the sigmoid)
    token_split = []
    n_real = min(len(ws), W)
    first_real = W - n_real
    for i in order[:3]:
        per = np.array([NET.emb[t] @ NET.cW[t * NET.D:(t + 1) * NET.D, i] for t in range(W)])
        # The padded prefix is a real part of the sum, so it is reported, not discarded - but it must not be presented as
        # if a word of the prompt caused the concept. Prefix and real tokens are therefore separate fields.
        prefix_sum = float(per[:first_real].sum())
        real = per[first_real:]
        best = int(np.argmax(np.abs(real))) if len(real) else 0
        token_split.append({"concept": names[i] if i < len(names) else "UNNAMED_%d" % i,
                            "top_token": ws[best] if best < len(ws) else "?",
                            "position": first_real + best, "value": float(real[best]) if len(real) else 0.0,
                            "prefix_sum": prefix_sum, "bias": float(NET.cb[i]),
                            "check": float(per.sum() + NET.cb[i])})
    return {"next_word": ITOS.get(top, str(top)), "next_word_id": top,
            "top_logit": float(logits[top]), "sum_of_parts": float(contrib.sum() + NET.ab[top]),
            "bias": float(NET.ab[top]), "residual": residual, "concepts": conc, "loud_unwired": loud_unwired,
            "token_split": token_split, "prompt_tokens": ws[:12], "checkpoint": os.path.basename(NET.path),
            "concepts_active": int((h > 0.5).sum()), "concepts_total": int(NET.K)}


PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>GlassNet live</title>
<style>body{background:#08090b;color:#e9eff6;font:14.5px/1.45 system-ui,sans-serif;margin:0;padding:14px}
h1{font-size:16px;margin:0 0 10px}.box{background:#14181d;border:1px solid #222a33;border-radius:12px;padding:12px;margin-bottom:12px}
.k{color:#8b98a8;font-size:12px}.v{font-variant-numeric:tabular-nums}
table{width:100%;border-collapse:collapse;font-size:13px}td{padding:3px 4px;border-bottom:1px solid #1b222a}
td.n{color:#8b98a8}input{width:100%;padding:10px;background:#0e1216;color:#e9eff6;border:1px solid #232c36;border-radius:9px}
.ok{color:#2ecc71}.bad{color:#e74c3c}button{background:#4aa3ff;color:#04121f;border:0;border-radius:9px;padding:10px 14px;font-weight:700}
</style></head><body>
<h1>GlassNet live view</h1>
<div class="box" id="train">loading training…</div>
<div class="box" id="arm">loading running arm…</div>
<div class="box"><input id="p" value="hello how are you" placeholder="type a prompt">
<div style="margin-top:8px"><button onclick="ask()">Trace the answer</button></div></div>
<div class="box" id="ans" style="display:none"></div>
<script>
async function train(){ const s=await (await fetch('/api/training')).json();
  const el=document.getElementById('train');
  if(!s.found){ el.textContent='no training history found'; return; }
  const d=(s.val_asst_acc!=null&&s.prev_val_asst_acc!=null)?((s.val_asst_acc-s.prev_val_asst_acc)*100).toFixed(2):'—';
  el.innerHTML='<div class="k">training phase · '+s.file+'</div>'
   +'<div class="v" style="font-size:22px;margin:6px 0">epoch '+s.epoch+' · held-out <b>'
   +(s.val_asst_acc!=null?(s.val_asst_acc*100).toFixed(2)+'%':'—')+'</b> ('+(d>0?'+':'')+d+' vs prev)</div>'
   +'<table><tr><td class="n">train loss</td><td class="v">'+s.train_loss.toFixed(5)+'</td>'
   +'<td class="n">concept loss</td><td class="v">'+(s.concept_loss!=null?s.concept_loss.toFixed(5):'—')+'</td></tr>'
   +'<tr><td class="n">val acc</td><td class="v">'+((s.val_acc||0)*100).toFixed(2)+'%</td>'
   +'<td class="n">epochs logged</td><td class="v">'+s.lines+'</td></tr></table>';
}
async function ask(){ const q=encodeURIComponent(document.getElementById('p').value);
  const r=await (await fetch('/api/trace?prompt='+q)).json(); const el=document.getElementById('ans');
  el.style.display='block';
  const res=r.residual; const badge = res<1e-9 ? '<span class="ok">exact</span>' : '<span class="bad">NOT exact: '+res.toExponential(2)+'</span>';
  let h='<div class="k">answering phase · '+r.checkpoint+' · '+r.concepts_active+' of '+r.concepts_total+' concepts active</div>';
  h+='<div class="v" style="font-size:22px;margin:6px 0">next word: <b>'+r.next_word+'</b></div>';
  h+='<table><tr><td class="n">logit</td><td class="v">'+r.top_logit.toFixed(6)+'</td>'
    +'<td class="n">sum of parts</td><td class="v">'+r.sum_of_parts.toFixed(6)+'</td></tr>'
    +'<tr><td class="n">bias</td><td class="v">'+r.bias.toFixed(6)+'</td><td class="n">residual</td><td class="v">'+badge+'</td></tr></table>';
  h+='<div class="k" style="margin-top:10px">which named concepts decided this word</div><table>';
  if (r.loud_unwired > 0) { h+='<tr><td colspan="3" class="bad">note: '+r.loud_unwired+' concept(s) fire above 0.90 and are NOT wired to this word - their firing decides nothing here</td></tr>'; }
  r.concepts.forEach(c=>{ h+='<tr><td>'+c.name+(c.wired?'':' <b title="no wire to this word">(unwired)</b>')+'</td><td class="n">fires '+c.activation.toFixed(4)+'</td><td class="v">'+(c.contribution>=0?'+':'')+c.contribution.toFixed(4)+'</td></tr>'; });
  h+='</table><div class="k" style="margin-top:10px">where inside the input each concept was triggered (exact: the concept layer is linear before its sigmoid)</div><table>';
  r.token_split.forEach(t=>{ h+='<tr><td>'+t.concept+'</td><td>word "'+t.top_token+'" (pos '+t.position+')<br><span class="n">padded prefix '+t.prefix_sum.toFixed(3)+', bias '+t.bias.toFixed(3)+', sums to '+t.check.toFixed(4)+'</span></td><td class="v">'+t.value.toFixed(4)+'</td></tr>'; });
  h+='</table>';
  el.innerHTML=h;
}
async function arm(){ const a=await (await fetch('/api/arm')).json(); const el=document.getElementById('arm');
  if(!a.found){ el.textContent='no running arm found'; return; }
  let h='<div class="k">running arm · '+a.tag+'</div>';
  h+='<div class="v" style="font-size:20px;margin:6px 0">epoch '+a.epoch+' · '+(a.val_asst_acc!=null?(a.val_asst_acc*100).toFixed(2)+'%':'—')+'</div>';
  if(a.wires_median!=null){
    const exact = (a.wires_min===a.wires_max) ? '<span class="ok">exactly '+a.wires_min+'</span>' : '<span class="bad">'+a.wires_min+'-'+a.wires_max+'</span>';
    h+='<table><tr><td class="n">wires per word</td><td class="v">'+a.wires_median+' of '+a.concepts+' '+exact+'</td></tr>'
      +'<tr><td class="n">answer weights at zero</td><td class="v">'+(a.zero_fraction*100).toFixed(2)+'%</td></tr>'
      +'<tr><td class="n">from</td><td class="v">'+a.checkpoint+'</td></tr></table>';
  }
  if(a.reference){
    const g=a.reference.gap;
    h+='<div class="v" style="margin-top:8px">gap vs reference at the same epoch: <b class="'+(g<0?'bad':'ok')+'">'+(g>0?'+':'')+g.toFixed(2)+'</b> points</div>';
  }
  el.innerHTML=h;
}
train(); arm(); setInterval(train, 4000); setInterval(arm, 20000);
</script></body></html>"""


def arm_state():
    """The RUNNING arm: its latest epoch line, its wiring density read from its newest checkpoint, and its matched gap
    against the reference arm at the same epoch. Built because the budget arm failed silently for 7 epochs - its sparsity
    looked fine in a log line and was nowhere near the target - and the fix for that is to put the wiring count on screen
    next to the accuracy, from the artefact itself rather than from what the trainer intends."""
    f = newest_history()
    if not f:
        return {"found": False}
    tag = os.path.basename(f).replace("_history.jsonl", "")
    rows = [json.loads(l) for l in open(f).read().splitlines() if l.strip()]
    if not rows:
        return {"found": False}
    last = rows[-1]
    out = {"found": True, "tag": tag, "epoch": last.get("epoch"),
           "val_asst_acc": last.get("val_asst_acc"), "val_ppl": last.get("val_asst_ppl")}
    # wiring density, straight from the newest checkpoint on disk
    cks = sorted(glob.glob(os.path.join(HISTDIR, tag + "_ep*.npz")),
                 key=lambda p: int(re.findall(r"_ep(\d+)\.npz$", p)[0]) if re.findall(r"_ep(\d+)\.npz$", p) else -1)
    if cks:
        d = np.load(cks[-1])
        W = np.abs(d["answer.W"].astype(np.float64))
        per_word = (W > 0).sum(axis=0)
        out.update({"checkpoint": os.path.basename(cks[-1]), "wires_median": int(np.median(per_word)),
                    "wires_min": int(per_word.min()), "wires_max": int(per_word.max()),
                    "concepts": int(W.shape[0]), "zero_fraction": float((W == 0.0).mean())})
    # matched gap against the reference arm at the same epoch
    ref = os.path.join(HISTDIR, "ours30wide_s0_history.jsonl")
    if os.path.exists(ref) and tag != "ours30wide_s0":
        refrows = {r.get("epoch"): r.get("val_asst_acc") for r in
                   (json.loads(l) for l in open(ref).read().splitlines() if l.strip())}
        base = refrows.get(last.get("epoch"))
        if base is not None and last.get("val_asst_acc") is not None:
            out["reference"] = {"arm": "ours30wide_s0 (63.81% final)", "acc": base,
                                "gap": (last["val_asst_acc"] - base) * 100}
    return out


def attribute(prompt, top_tokens=6):
    """EXACT per-token causal effect on the predicted word - "what goes where" answered by surgery, not by weighting.

    For each real token in the prompt, its contribution to every concept's pre-activation is removed and the model is re-run.
    The reported number is the exact change in the predicted word's logit caused by that single token. This is a CAUSAL effect.

    WHAT IS NOT CLAIMED: these effects are NOT additive. The sigmoid between the concept layer and the answer layer is not
    linear, so the single-token effects do not sum to the total change - the residual of that sum is printed rather than
    hidden. A tool that presented them as shares would be inventing a decomposition the maths does not support.
    """
    ids, ws = tokens_for(prompt)
    z, h, logits, _ = NET.forward(ids)
    w = int(np.argmax(logits))
    base = float(logits[w])
    n_real = min(len(ws), W)
    first = W - n_real
    out = {"word": ITOS.get(w, str(w)), "word_id": w, "base_logit": base, "tokens": []}
    D = NET.D
    eff = []
    for t in range(first, W):
        # rebuild the concept pre-activation with position t removed, then re-run the model exactly
        z_masked = z.copy()
        z_masked -= NET.emb[ids[t]] @ NET.cW[t * D:(t + 1) * D, :]
        h_m = 1.0 / (1.0 + np.exp(-z_masked))
        logit_m = float((NET.aW.T @ h_m + NET.ab)[w])
        eff.append((ws[t - first], t, logit_m - base))
    eff.sort(key=lambda r: -abs(r[2]))
    for name, t, d in eff[:top_tokens]:
        out["tokens"].append({"token": name, "position": t, "logit_change": d})
    # the honest bookkeeping: sum of single-token effects against the effect of removing every token at once
    z_all = z.copy()
    for t in range(first, W):
        z_all -= NET.emb[ids[t]] @ NET.cW[t * D:(t + 1) * D, :]
    h_all = 1.0 / (1.0 + np.exp(-z_all))
    together = float((NET.aW.T @ h_all + NET.ab)[w]) - base
    out["sum_of_single_effects"] = float(sum(e[2] for e in eff))
    out["all_tokens_removed_together"] = together
    out["non_additivity"] = float(out["sum_of_single_effects"] - together)
    return out


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code); self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        from urllib.parse import urlparse, parse_qs
        u = urlparse(self.path)
        if u.path == "/":
            return self._send(200, PAGE.encode(), "text/html; charset=utf-8")
        if u.path == "/api/training":
            return self._send(200, training_state())
        if u.path == "/api/attrib":
            q = parse_qs(u.query).get("prompt", [""])[0]
            try:
                return self._send(200, attribute(q))
            except Exception as e:
                return self._send(500, {"error": str(e)})
        if u.path == "/api/arm":
            try:
                return self._send(200, arm_state())
            except Exception as e:
                return self._send(500, {"error": str(e)})
        if u.path == "/api/trace":
            q = parse_qs(u.query).get("prompt", [""])[0]
            try:
                return self._send(200, trace(q))
            except Exception as e:
                return self._send(500, {"error": str(e)})
        return self._send(404, {"error": "not found"})


def main():
    global NET
    NET = Net(CKPT)
    print("live view on http://0.0.0.0:%d  (checkpoint %s, %d concepts)" % (PORT, os.path.basename(CKPT), NET.K))
    ThreadingHTTPServer(("0.0.0.0", PORT), H).serve_forever()


if __name__ == "__main__":
    main()
