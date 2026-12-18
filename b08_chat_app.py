#!/usr/bin/env python3
"""b08_chat_app.py - LOCAL desktop chat for GlassNet models. Binds 127.0.0.1 ONLY,
zero outbound network. Model selector: b08 (MoE, the talker) / dense50 (ctx-50M SFT).
App carries no weights: it opens the model files from lens/runs/ like any document."""
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PORT = int(os.environ.get("GLASSNET_CHAT_PORT", "8799"))
RUNS = "lens/runs"

HTML = """<!doctype html><html><head><meta charset="utf-8"><title>GlassNet Chat</title>
<style>
 body{background:#141518;color:#e6e6e6;font-family:ui-monospace,Menlo,monospace;
      margin:0;display:flex;flex-direction:column;height:100vh}
 header{padding:10px 16px;background:#1b1d21;display:flex;gap:12px;align-items:center;
        border-bottom:1px solid #2a2d33}
 select,button{background:#26282e;color:#e6e6e6;border:1px solid #3a3d45;border-radius:6px;
        padding:6px 10px;font-family:inherit}
 button{cursor:pointer} button:hover{background:#33363e}
 #log{flex:1;overflow-y:auto;padding:16px;line-height:1.55}
 .u{color:#7fb4ff;margin:6px 0}
 .a{color:#e6e6e6;margin:6px 0;white-space:pre-wrap}
 .m{color:#6a6d75;font-size:11px}
 #bar{display:flex;gap:8px;padding:10px 16px;background:#1b1d21;border-top:1px solid #2a2d33}
 input{flex:1;background:#26282e;color:#e6e6e6;border:1px solid #3a3d45;border-radius:6px;
       padding:9px;font-family:inherit}
 .accent{color:#e8b64c}
</style></head><body>
<header><b class="accent">GlassNet Chat</b><span class="m">local-only - nothing leaves this PC</span>
 <select id="model"><option value="b08">b08 MoE (the talker)</option>
 <option value="dense50">dense 50M SFT</option></select></header>
<div id="log"></div>
<div id="bar"><input id="q" placeholder="say something..." autofocus>
<button onclick="send()">send</button></div>
<script>
function esc(s){return s.replace(/&/g,'&amp;').replace(/</g,'&lt;')}
async function send(){
  const q=document.getElementById('q').value.trim(); if(!q)return;
  document.getElementById('q').value='';
  const log=document.getElementById('log');
  log.insertAdjacentHTML('beforeend','<div class="u">you: '+esc(q)+'</div>');
  log.insertAdjacentHTML('beforeend','<div class="a" id="w">...</div>');
  log.scrollTop=log.scrollHeight;
  const r=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({q:q,model:document.getElementById('model').value})});
  const j=await r.json();
  document.getElementById('w').outerHTML='<div class="a">'+esc(j.text)+
    '</div><div class="m">'+esc(j.meta)+'</div>';
  log.scrollTop=log.scrollHeight;
}
document.getElementById('q').addEventListener('keydown',e=>{if(e.key=='Enter')send()});
</script></body></html>"""

LOCK = threading.Lock()
STATE = {}


def load_b08():
    import torch
    from bpe import BPETokenizer
    from offload_train import build_b08, expert_param_iter
    from distill_b08_session_v2 import OffloadSGD32
    tok = BPETokenizer.load("data/chat/tokenizer.json")
    m, cfg = build_b08(vocab=5656)
    for pool in m.experts:
        for e in pool:
            e.evict()
    off = OffloadSGD32(m, lr=1e-4)
    ck = torch.load(os.path.join(RUNS, "distill-b08-s1/latest.pt"), map_location="cpu",
                    weights_only=False)
    m.load_state_dict(ck["shared"], strict=False)
    step = ck["step"]
    masters = {tuple(int(x) if x.isdigit() else x for x in k.split("|")): v
               for k, v in ck["masters"].items()}
    del ck
    for (li, ei, tag), _ in expert_param_iter(m):
        off.masters[(li, ei, tag)] = masters[(li, ei, tag)].float()
    off.refresh_hosts()
    del masters
    m = m.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    print("[app] b08 loaded (ckpt step %s)" % step, flush=True)
    return {"kind": "b08", "m": m, "tok": tok, "off": off, "step": step}


def load_dense():
    import torch
    from bpe import BPETokenizer
    from glassnet_ctx import GlassNetCtx
    tok = BPETokenizer.load("data/chat/tokenizer.json")
    ck = torch.load(os.path.join(RUNS, "roll-SPEAK-50M/best.pt"), map_location="cpu",
                    weights_only=False)
    best_val = ck.get("best_val")
    ck_step = ck.get("step")
    m = GlassNetCtx(5656, "50M")
    m.load_state_dict(ck["state_dict"])
    del ck
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = m.to(dev).eval()
    print("[app] dense50 loaded (best_val %s)" % best_val, flush=True)
    return {"kind": "dense", "m": m, "tok": tok, "step": ck_step}


def gen_b08(S, q):
    import torch
    m, tok, off = S["m"], S["tok"], S["off"]
    ids = tok.encode("<user> " + q + "<assistant>", add_bos=False)
    x = torch.tensor(ids, device=next(m.parameters()).device).unsqueeze(0)
    gen = []
    for li in range(m.cfg.n_layers):        # gather ONCE per response (not per token):
        off.gather_layer(li)                # per-token gather+evict was ~1 s/token
    try:
        for _ in range(128):
            with torch.no_grad():
                lg = m.forward_train(x)[0]
            last = lg[0, -1].float().clone()
            for t in gen[-8:]:
                last[t] /= 1.15
            nt = int(torch.multinomial(torch.softmax(last / 0.7, -1), 1))
            if nt == 2 or (len(gen) >= 16 and gen[-8:] == gen[-16:-8]):
                break
            gen.append(nt)
            x = torch.cat([x, torch.tensor([[nt]], device=x.device)], 1)
    finally:
        off.evict_all()                     # free experts after every response (VRAM law)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return tok.decode(gen)


def gen_dense(S, q):
    import torch
    m, tok = S["m"], S["tok"]
    x = torch.tensor(tok.encode(q, add_bos=False), device=next(m.parameters()).device).unsqueeze(0)
    gen = []
    for _ in range(128):
        with torch.no_grad():
            lg = m.forward_train(x)[0]
        last = lg[0, -1].float().clone()
        for t in gen[-8:]:
            last[t] /= 1.15
        nt = int(torch.multinomial(torch.softmax(last / 0.7, -1), 1))
        if nt == 2 or (len(gen) >= 16 and gen[-8:] == gen[-16:-8]):
            break
        gen.append(nt)
        x = torch.cat([x, torch.tensor([[nt]], device=x.device)], 1)
    return tok.decode(gen)


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="text/html"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send(200, HTML.encode())

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(n) or b"{}")
        model = req.get("model", "b08")
        q = (req.get("q") or "").strip()
        if not q:
            self._send(200, json.dumps({"text": "(empty)", "meta": ""}).encode(),
                       "application/json")
            return
        if model not in STATE:
            self._send(200, json.dumps({
                "text": "(the %s model is still loading from disk - try again in a minute)"
                        % model,
                "meta": "loading"}).encode(), "application/json")
            return
        with LOCK:
            try:
                S = STATE[model]
                t0 = time.time()
                text = gen_b08(S, q) if S["kind"] == "b08" else gen_dense(S, q)
                meta = "model=%s step=%s %.1fs | local-only" % (
                    model, S.get("step", "?"), time.time() - t0)
            except Exception as e:
                text = "(model error: %s)" % str(e)[:200]
                meta = "error"
        self._send(200, json.dumps({"text": text, "meta": meta}).encode(),
                   "application/json")


def preload():
    time.sleep(1)
    try:
        STATE["b08"] = load_b08()
    except Exception as e:
        print("[app] b08 load FAILED: %s" % str(e)[:200], flush=True)
    try:
        STATE["dense50"] = load_dense()
    except Exception as e:
        print("[app] dense50 load FAILED: %s" % str(e)[:200], flush=True)


if __name__ == "__main__":
    print("[app] GlassNet Chat on http://127.0.0.1:%d - local only, no internet" % PORT, flush=True)
    threading.Thread(target=preload, daemon=True).start()
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
