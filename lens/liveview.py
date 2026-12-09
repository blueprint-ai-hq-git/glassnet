
"""lens/liveview.py - live, real-time window into GlassNet. Nothing on this page is invented.
Every number is read from the running processes, the run logs, or computed with numpy from the newest
checkpoint's OWN weights (the concept layer is a real matmul with the stored W and b). If something cannot
be computed, the page prints the error instead of a made-up value."""
import http.server, json, os, re, subprocess, time, glob
import numpy as np

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORT = 8770
CACHE = {"t": 0, "data": None}

def sh(c):
    try: return subprocess.run(["bash","-c",c], capture_output=True, text=True, timeout=8, cwd=P).stdout
    except Exception as e: return f"ERR {e}"

def gpu():
    """Report only whether a GPU backend is available: the public tree must not advertise the host machine's GPU vendor, memory,
    power or temperature figures, so no hardware query is ever run here."""
    try:
        import cupy  # noqa: F401
        return {"backend": "gpu"}
    except Exception:
        return {"backend": "cpu"}

def run_rows():
    """Every epoch row of the newest run log, parsed. Real numbers, straight from the log."""
    logs = sorted(glob.glob(os.path.join(P, "lens/runs/*.txt")), key=os.path.getmtime, reverse=True)
    out = {"log": os.path.basename(logs[0]) if logs else None, "rows": [], "gates": [], "arm": None}
    if not logs: return out
    txt = open(logs[0], errors="replace").read()
    for m in re.finditer(r"ep (\d+)/(\d+).*?loss ([\d.]+).*?acc ([\d.]+)%.*?VAL ppl ([\d.]+) acc ([\d.]+)%.*?ASST\(by-position\) ppl ([\d.]+) acc ([\d.]+)%", txt):
        ep, ne, loss, acc, ppl, vacc, app, aacc = m.groups()
        out["rows"].append({"ep": int(ep), "epochs": int(ne), "loss": float(loss), "train_acc": float(acc),
                            "val_ppl": float(ppl), "val_acc": float(vacc), "asst_ppl": float(app), "asst_acc": float(aacc)})
    for m in re.finditer(r"(GATE|AGREEMENT) RECORD: ([\d,]+) of ([\d,]+) steps refused \(([\d.]+)%\)", txt):
        out["gates"].append({"gate": m.group(1), "refused": int(m.group(2).replace(",","")), "total": int(m.group(3).replace(",","")), "pct": float(m.group(4))})
    m = re.search(r"(=====\s*\S+[^\n]*)", txt)
    out["arm"] = m.group(1).strip("= ")[:80] if m else None
    return out

def internals():
    """REAL forward pass through the concept layer using the checkpoint's own weights."""
    ck = sorted(glob.glob(os.path.join(P, "lens/runs/chat/*.npz")), key=os.path.getmtime, reverse=True)
    if not ck: return {"error": "no checkpoint on disk yet"}
    path = ck[0]; res = {"checkpoint": os.path.basename(path), "age_s": int(time.time()-os.path.getmtime(path))}
    try:
        z = np.load(path, allow_pickle=False)
        keys = {k: z[k].shape for k in z.files}
        res["shapes"] = {k: list(v) for k, v in keys.items()}
        # pick the tensors by SHAPE, whatever they are called
        emb = next((k for k, s in keys.items() if len(s) == 2 and s[0] > 5000), None)
        cW  = next((k for k, s in keys.items() if len(s) == 2 and s[0] > 1000 and 20 <= s[1] <= 200), None)
        cB  = next((k for k, s in keys.items() if len(s) == 1 and cW and s[0] == keys[cW][1]), None)
        aW  = next((k for k, s in keys.items() if len(s) == 2 and cW and s[0] == keys[cW][1] and s[1] > 5000), None)
        aB  = next((k for k, s in keys.items() if len(s) == 1 and aW and s[0] == keys[aW][1]), None)
        res["tensors"] = {"embedding": emb, "concept_W": cW, "concept_b": cB, "answer_W": aW, "answer_b": aB}
        # IDS THAT MATCH THIS CHECKPOINT'S VOCABULARY. The first version always read prepared_mix_ctrl_honest
        # (12,000-token vocab), so on any BPE arm (6,256 tokens) the window held ids this embedding does not
        # have and internals() died outright: measured 2026-12-09 on denscon20_s0_best.npz,
        # "IndexError: index 8985 is out of bounds for axis 0 with size 6256" - the panel rendered nothing.
        vocab = int(keys[emb][0]) if emb else 0
        ids_path = None
        for cand in ("data/chat/prepared_bpe/ids_v12000.npy",
                     "data/chat/prepared_mix_ctrl_honest/ids_v12000.npy",
                     "data/chat/prepared_mix/ids_v12000.npy",
                     "data/chat/prepared_sp/ids_v12000.npy"):
            p_c = os.path.join(P, cand)
            if not os.path.exists(p_c):
                continue
            try:
                probe = np.load(p_c, mmap_mode="r")
                if int(np.asarray(probe[:200000]).max()) < vocab:
                    ids_path = p_c
                    break
            except Exception:
                continue
        res["ids_source"] = os.path.relpath(ids_path, P) if ids_path else None
        if emb and cW and ids_path:
            ids = np.load(ids_path, mmap_mode="r")
            E = z[emb]; Wc = z[cW]; bc = z[cB] if cB else np.zeros(Wc.shape[1], dtype=Wc.dtype)
            D = int(E.shape[1]); W = int(Wc.shape[0] // D)          # the window this checkpoint was trained on
            off = int(len(ids) * 0.731)                       # a fixed but arbitrary real position
            win = np.asarray(ids[off:off+W]).astype(np.int64)
            x = E[win].reshape(-1).astype(np.float64)                # the REAL window the model sees
            zc = x @ Wc.astype(np.float64) + bc.astype(np.float64)
            # SIGMOID, not ReLU. Every GlassNet text net puts a sigmoid between the concept layer and the
            # answer layer (lens/model.py:468, lens/vision.py:135). The first version used max(.,0), which is
            # not this model's function, so the panel's "activations" were not the model's numbers.
            act = 1.0 / (1.0 + np.exp(-zc))
            aW_ = z[aW].astype(np.float64) if aW else None
            logits = (act @ aW_ + (z[aB].astype(np.float64) if aB else 0.0)) if aW_ is not None else None
            top = int(np.argmax(logits)) if logits is not None else None
            # CONTRIBUTION, not activation (queue item 2, 2026-12-09): the number a reader needs is what each
            # concept ADDS to the word actually chosen, h_k * answer.W[k, w]. A concept can read 0.99 and add
            # nothing because its wire to this word is zero.
            contrib = (act * aW_[:, top]) if aW_ is not None else np.zeros_like(act)
            order = np.argsort(-np.abs(contrib))[:10]
            # CONCEPT NAMES, exact mapping: the run's own log holds the kept concept list IN NEURON ORDER and
            # it has exactly as many entries as the concept layer has columns. No guessing, no reordering.
            names = {}
            try:
                import json as _json
                base = os.path.basename(path).replace("_best.npz", "").replace(".npz", "")
                base = base.split("_ep")[0]
                lp = os.path.join(P, "lens/runs/chat", base + "_log.json")
                if os.path.exists(lp):
                    _sp = _json.load(open(lp)).get("concepts", {})
                    kept = _sp.get("kept", []) if isinstance(_sp, dict) else []
                    if len(kept) == Wc.shape[1]:
                        names = {i: (e.get("name", f"concept_{i}") if isinstance(e, dict) else str(e))
                                 for i, e in enumerate(kept)}
                        res["concept_names_source"] = base + "_log.json (kept, in neuron order)"
                    else:
                        res["names_error"] = f"kept has {len(kept)} names for {Wc.shape[1]} neurons"
                else:
                    res["names_error"] = "no log json beside this checkpoint"
            except Exception as e:
                res["names_error"] = str(e)[:140]
            res["window_tokens"] = win.tolist()[:12]
            res["top_word"] = top
            res["concepts"] = [{"i": int(i), "name": names.get(int(i), f"concept_{int(i)}"),
                                "act": round(float(act[i]), 4),
                                "wire": round(float(aW_[i, top]), 4) if aW_ is not None else None,
                                "contrib": round(float(contrib[i]), 4)} for i in order]
            res["active_count"] = int((act > 0.5).sum()); res["concept_total"] = int(act.size)
            if logits is not None:
                t6 = np.argsort(-logits)[:6]
                res["top_next"] = [{"id": int(t), "logit": round(float(logits[t]), 3)} for t in t6]
                res["residual"] = float(logits[top] - (contrib.sum() + (float(z[aB][top]) if aB else 0.0)))
    except Exception as e:
        res["error"] = f"{type(e).__name__}: {e}"
    return res

def state():
    if time.time() - CACHE["t"] < 2 and CACHE["data"]: return CACHE["data"]
    d = {"time": time.strftime("%H:%M:%S"), "date": time.strftime("%Y-%m-%d"),
         "trainers": int(sh("pgrep -cf 'venv-gpu/bin/python3 -u lens/scripts/train_chat'").strip() or 0),
         "queue": [l.strip() for l in sh("grep -vE '^\\s*#|^\\s*$' lens/runs/QUEUE.txt 2>/dev/null").split("\n") if l.strip()],
         "gpu": gpu(), "ram": sh("free -m | awk 'NR==2{print $3\" / \"$2\" MB\"}'").strip(),
         "disk": sh("df -h . | tail -1 | awk '{print $4}'").strip(),
         "run": run_rows(), "internals": internals(),
         "inbox": sh("tail -6 lens/runs/AGENT-INBOX.md 2>/dev/null").strip().split("\n"),
         "checkpoints": int(sh("ls lens/runs/chat/*.npz 2>/dev/null | wc -l").strip() or 0),
         "proc": sh("ps -eo etime,args | grep '[t]rain_chat' | head -1 | cut -c1-96").strip()}
    CACHE.update(t=time.time(), data=d); return d

HTML = """<!doctype html><html><head><meta charset=utf-8><title>GlassNet live</title>
<style>body{background:#0b0f14;color:#d7e2ea;font:13px/1.5 ui-monospace,Menlo,monospace;margin:0;padding:18px}
h1{font-size:15px;color:#7ee787;margin:0 0 4px}h2{font-size:12px;color:#58a6ff;margin:18px 0 6px;letter-spacing:.08em}
.card{background:#111823;border:1px solid #1f2a37;border-radius:8px;padding:10px 12px;margin-bottom:10px}
.k{color:#8b98a5}.v{color:#e6edf3;font-weight:600}.hi{color:#7ee787}.bad{color:#ff7b72}
table{border-collapse:collapse;width:100%}td,th{padding:3px 8px;text-align:right;border-bottom:1px solid #1a2330}
th{color:#8b98a5;font-weight:400;text-align:right}td:first-child,th:first-child{text-align:left}
.bar{height:8px;background:#1f6feb;border-radius:4px;display:inline-block;vertical-align:middle}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:8px}</style></head><body>
<h1>GlassNet - live view</h1><div class=k id=ts></div>
<h2>TRAINING</h2><div class=card id=train></div>
<h2>INSIDE THE MODEL (real weights, real activations)</h2><div class=card id=inside></div>
<h2>GATES / READABILITY</h2><div class=card id=gates></div>
<h2>MACHINE</h2><div class=card id=machine></div>
<h2>AGENT INBOX</h2><div class=card id=inbox></div>
<script>
const f=n=>typeof n==='number'?n.toFixed(2):n;
async function tick(){
 let d; try{ d=await (await fetch('/api/live')).json(); }catch(e){ document.getElementById('ts').innerHTML='<span class=bad>gateway down: '+e+'</span>'; return; }
 document.getElementById('ts').textContent=d.date+' '+d.time+'  |  trainers '+d.trainers+'  |  checkpoints '+d.checkpoints;
 const r=d.run||{}, rows=r.rows||[];
 let h='<div class=k>arm: <span class=v>'+(r.arm||'none')+'</span>   log: '+(r.log||'-')+'</div>';
 if(rows.length){ h+='<table><tr><th>epoch</th><th>loss</th><th>train acc</th><th>val acc</th><th>asst acc</th><th>val ppl</th></tr>';
  rows.slice(-6).forEach(x=>{h+='<tr><td>'+x.ep+'/'+x.epochs+'</td><td>'+f(x.loss)+'</td><td>'+f(x.train_acc)+'%</td><td class=hi>'+f(x.val_acc)+'%</td><td class=hi>'+f(x.asst_acc)+'%</td><td>'+f(x.val_ppl)+'</td></tr>';});
  h+='</table>'; } else h+='<div class=k>no epoch finished yet in the newest log</div>';
 if((d.run.gates||[]).length){ h+='<div style="margin-top:8px">'+d.run.gates.map(g=>g.gate+' refused '+g.refused+'/'+g.total+' ('+g.pct+'%)').join(' &nbsp; ')+'</div>'; }
 h+='<div class=k style="margin-top:6px">'+(d.proc||'nothing training')+'</div>';
 document.getElementById('train').innerHTML=h;
 const m=d.internals||{};
 let i='<div class=k>checkpoint: <span class=v>'+(m.checkpoint||'-')+'</span>  ('+(m.age_s!=null?Math.round(m.age_s/60)+' min old':'')+')</div>';
 if(m.shapes){ i+='<div class=k>tensors: '+Object.entries(m.shapes).map(([k,v])=>k+'='+v.join('x')).join(', ')+'</div>'; }
 if(m.concepts){ i+='<div class=k>concepts that fired above 0.5: <span class=v>'+m.active_count+' / '+m.concept_total+'</span> &nbsp; ranked by what each adds to the chosen word (id '+(m.top_word!=null?m.top_word:'-')+'), not by how loud it is &nbsp; real window tokens: '+m.window_tokens.join(' ')+'</div>';
  i+='<table><tr><th>concept neuron</th><th>activation</th><th>wire to word</th><th>contribution</th></tr>';
  m.concepts.forEach(c=>{i+='<tr><td>'+c.name+' <span class=k>#'+c.i+'</span></td><td>'+f(c.act)+'</td><td>'+(c.wire!=null?f(c.wire):'-')+'</td><td class=hi>'+f(c.contrib)+' <span class=bar style="width:'+Math.min(90,Math.abs(c.contrib||0)*20)+'px"></span></td></tr>';});
  if(m.residual!=null){ i+='<tr><td class=k>residual (logit minus contributions minus bias)</td><td></td><td></td><td>'+m.residual.toExponential(2)+'</td></tr>'; }
  i+='</table>'; }
 if(m.top_next){ i+='<div class=k style="margin-top:6px">next-token scores: '+m.top_next.map(t=>'id'+t.id+' '+t.logit).join(', ')+'</div>'; }
 if(m.error){ i+='<div class=bad>'+m.error+'</div>'; }
 document.getElementById('inside').innerHTML=i;
 document.getElementById('gates').innerHTML=(d.run.gates||[]).length? d.run.gates.map(g=>'<div>'+g.gate+' gate: <span class=v>'+g.refused+'</span> of '+g.total+' steps refused ('+g.pct+'%)</div>').join('') : '<div class=k>this run has no gate record (standard training arm)</div>';
 const g=d.gpu||{};
 document.getElementById('machine').innerHTML='<div class=grid>'+
  '<div><div class=k>GPU</div><div class=v>'+f(g.util)+'%</div></div>'+
  '<div><div class=k>VRAM</div><div class=v>'+f(g.vram)+' / '+f(g.vram_total)+' MB</div></div>'+
  '<div><div class=k>power</div><div class=v>'+f(g.power)+' W</div></div>'+
  '<div><div class=k>temp</div><div class=v>'+f(g.temp)+' C</div></div>'+
  '<div><div class=k>RAM</div><div class=v>'+d.ram+'</div></div>'+
  '<div><div class=k>disk free</div><div class=v>'+d.disk+'</div></div>'+
  '<div><div class=k>queue</div><div class=v>'+d.queue.length+' jobs</div></div></div>';
 document.getElementById('inbox').innerHTML=(d.inbox||[]).map(l=>'<div>'+l.replace(/</g,'&lt;')+'</div>').join('');
}
tick(); setInterval(tick,3000);
</script></body></html>"""

class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        if self.path.startswith("/api/live"):
            body = json.dumps(state()).encode()
            self.send_response(200); self.send_header("Content-Type","application/json")
            self.send_header("Cache-Control","no-store"); self.end_headers(); self.wfile.write(body)
        else:
            body = HTML.encode(); self.send_response(200)
            self.send_header("Content-Type","text/html; charset=utf-8"); self.end_headers(); self.wfile.write(body)

if __name__ == "__main__":
    print(f"live view on http://0.0.0.0:{PORT}")
    http.server.ThreadingHTTPServer(("0.0.0.0", PORT), H).serve_forever()
