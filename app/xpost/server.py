#!/usr/bin/env python3
"""XPOST - a tiny web app for posting to X from a phone that cannot run the X app (LineageOS).

WHY IT WORKS WITHOUT API KEYS. X's API needs a registered developer app plus OAuth signing, which is a wall between him
and a post. X's own web intent (https://twitter.com/intent/tweet?text=...) works in any browser, including a
de-blobbed LineageOS browser, and uses his normal logged-in session. So this app composes, counts, splits threads and
hands a ready intent URL to the phone's browser. That path needs no credentials, no developer account and no money.

OPTIONAL API MODE. If X_* credentials are later added to ~/.config/glassnet/x-keys.env (mode 600, never printed by this
app), the same UI can post directly through API v2 with OAuth 1.0a, signed here with hmac/sha1 from the standard
library. Without them the Post button is plainly labelled as opening the browser instead - it never pretends to post.

WHAT IT STORES: drafts in app/xpost/drafts.json on this machine only. Nothing is sent anywhere except X itself, and
nothing about this machine appears in the served pages.
"""
import base64, hashlib, hmac, json, os, re, secrets, sys, time, urllib.parse, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
DRAFTS = os.path.join(HERE, "drafts.json")
KEYS = os.path.expanduser("~/.config/glassnet/x-keys.env")
PORT = int(os.environ.get("XPOST_PORT", "8770"))
URL_LEN = 23          # X counts every link as 23 characters, whatever its real length


def count(text):
    """X-style weighted length: links count 23, everything else counts as characters."""
    n = 0
    for tok in re.split(r"(\s+)", text):
        if re.match(r"https?://", tok):
            n += URL_LEN
        else:
            n += len(tok)
    return n


def split_thread(text, limit=280):
    """Split on blank lines first, then by sentence, so every chunk fits X's limit."""
    chunks = [c.strip() for c in re.split(r"\n\s*\n", text) if c.strip()]
    out = []
    for c in chunks:
        while count(c) > limit:
            cut = c.rfind(". ", 0, limit)
            if cut < 40:
                cut = c.rfind(" ", 0, limit)
            if cut < 20:
                cut = limit
            out.append(c[:cut + 1].strip())
            c = c[cut + 1:].strip()
        if c:
            out.append(c)
    return out


def read_creds():
    if not os.path.exists(KEYS):
        return None
    kv = {}
    for line in open(KEYS):
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1); kv[k.strip()] = v.strip()
    need = ("X_API_KEY", "X_API_SECRET", "X_TOKEN", "X_TOKEN_SECRET")
    return kv if all(k in kv and kv[k] for k in need) else None


def oauth_header(method, url, creds, params=None):
    """OAuth 1.0a signature, hand-rolled on hmac/sha1 - no third-party library."""
    params = dict(params or {})
    oauth = {
        "oauth_consumer_key": creds["X_API_KEY"],
        "oauth_nonce": secrets.token_hex(16),
        "oauth_signature_method": "HMAC-SHA1",
        "oauth_timestamp": str(int(time.time())),
        "oauth_token": creds["X_TOKEN"],
        "oauth_version": "1.0",
    }
    allp = {**params, **oauth}
    enc = lambda s: urllib.parse.quote(str(s), safe="~")
    norm = "&".join("%s=%s" % (enc(k), enc(allp[k])) for k in sorted(allp))
    base = "&".join([method.upper(), enc(url), enc(norm)])
    key = "%s&%s" % (enc(creds["X_API_SECRET"]), enc(creds["X_TOKEN_SECRET"]))
    sig = base64.b64encode(hmac.new(key.encode(), base.encode(), hashlib.sha1).digest()).decode()
    oauth["oauth_signature"] = sig
    return "OAuth " + ", ".join('%s="%s"' % (enc(k), enc(v)) for k, v in sorted(oauth.items()))


class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body)
        b = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def log_message(self, *a):
        pass                                   # keep the console clean; nothing here is worth logging

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            return self._send(200, open(os.path.join(HERE, "index.html"), "rb").read(), "text/html; charset=utf-8")
        if self.path == "/api/state":
            creds = read_creds()
            return self._send(200, {"api_mode": bool(creds),
                                    "mode_label": "direct API posting" if creds else "opens X in your browser (no keys needed)",
                                    "drafts": json.load(open(DRAFTS)) if os.path.exists(DRAFTS) else []})
        return self._send(404, {"error": "not found"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n).decode() or "{}")
        if self.path == "/api/count":
            text = body.get("text", "")
            chunks = split_thread(text)
            return self._send(200, {"weighted": count(text), "chunks": chunks,
                                    "chunk_lengths": [count(c) for c in chunks]})
        if self.path == "/api/drafts":
            json.dump(body.get("drafts", []), open(DRAFTS, "w"), indent=1)
            return self._send(200, {"saved": True})
        if self.path == "/api/intent":
            text = body.get("text", "")
            url = "https://twitter.com/intent/tweet?text=" + urllib.parse.quote(text)
            return self._send(200, {"url": url, "weighted": count(text)})
        if self.path == "/api/post":
            text = body.get("text", "")
            creds = read_creds()
            if not creds:
                return self._send(200, {"posted": False, "reason": "no credentials",
                                        "fallback": "https://twitter.com/intent/tweet?text=" + urllib.parse.quote(text)})
            if count(text) > 280:
                return self._send(400, {"posted": False, "reason": "over 280 weighted characters"})
            url = "https://api.twitter.com/2/tweets"
            data = json.dumps({"text": text}).encode()
            req = urllib.request.Request(url, data=data, method="POST",
                                         headers={"Authorization": oauth_header("POST", url, creds),
                                                  "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    return self._send(200, {"posted": True, "response": json.loads(r.read().decode())})
            except Exception as e:
                detail = ""
                try: detail = e.read().decode()[:300]
                except Exception: pass
                return self._send(502, {"posted": False, "reason": str(e), "detail": detail})
        return self._send(404, {"error": "not found"})


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("0.0.0.0", PORT), H)
    print("xpost listening on http://0.0.0.0:%d  (open it from the phone on the same wifi)" % PORT)
    srv.serve_forever()
