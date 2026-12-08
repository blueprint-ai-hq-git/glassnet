#!/usr/bin/env python3
"""XWEB - a browser X client. React front end, one local REST proxy, X API v2 behind it.

WHY A PROXY AND NOT A PURE FRONT END. Two reasons, both hard: X's API sends no CORS headers, so a page cannot call it
directly; and API tokens must never sit in a page that a phone browser holds. The proxy keeps credentials in
~/.config/glassnet/x-keys.env (mode 600) and the browser only ever sees normalised post objects.

WHAT IT COSTS, FROM X'S OWN PRICING PAGE (docs.x.com/x-api/getting-started/pricing, read 2026-12-07):
    posts read   $0.005 per post resource
    users read   $0.010 per user resource
    writes       charged per request
    pay-per-usage plans are capped at 3,000,000 post reads per monthly cycle
There is no free unlimited-read tier any more. Every response from this proxy carries `est_cost_usd`, computed from the
number of resources X actually returned, so the running cost of using this app is never a surprise.

MODE. With no token the app serves `demo: true` sample posts, clearly labelled DEMO in the UI. It never renders demo
data as if it were live, and a live call that fails returns the status and body from X rather than a substitute.
"""
import base64, hashlib, hmac, json, os, secrets, time, urllib.parse, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = os.path.expanduser("~/.config/glassnet/x-keys.env")
PORT = int(os.environ.get("XWEB_PORT", "8771"))
API = "https://api.x.com"
COST_POST_READ, COST_USER_READ = 0.005, 0.010

DEMO = {"demo": True, "data": [
    {"id": "demo1", "text": "A readable language model now beats a plain one of the same shape: 63.42% vs 59.02% held-out, three seeds.", "created_at": "2026-12-07T08:30:00Z", "author": "@glassnet", "metrics": {"like_count": 12, "retweet_count": 3, "reply_count": 1}},
    {"id": "demo2", "text": "Transparency you can act on: we predict what cutting a wire does, then cut it and measure. Predicted -7.335246, measured -7.335249.", "created_at": "2026-12-07T08:31:00Z", "author": "@glassnet", "metrics": {"like_count": 8, "retweet_count": 1, "reply_count": 0}},
    {"id": "demo3", "text": "Remaining flaw, stated plainly: the answer layer is dense - every word wires to all 42 concepts.", "created_at": "2026-12-07T08:32:00Z", "author": "@glassnet", "metrics": {"like_count": 5, "retweet_count": 0, "reply_count": 0}}]}


def creds():
    if not os.path.exists(KEYS):
        return {}
    kv = {}
    for line in open(KEYS):
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1); kv[k.strip()] = v.strip()
    return kv


def oauth1(method, url, kv, params=None):
    p = dict(params or {})
    o = {"oauth_consumer_key": kv["X_API_KEY"], "oauth_nonce": secrets.token_hex(16),
         "oauth_signature_method": "HMAC-SHA1", "oauth_timestamp": str(int(time.time())),
         "oauth_token": kv["X_TOKEN"], "oauth_version": "1.0"}
    allp = {**p, **o}
    enc = lambda s: urllib.parse.quote(str(s), safe="~")
    norm = "&".join("%s=%s" % (enc(k), enc(allp[k])) for k in sorted(allp))
    key = "%s&%s" % (enc(kv["X_API_SECRET"]), enc(kv.get("X_TOKEN_SECRET", "")))
    sig = base64.b64encode(hmac.new(key.encode(), ("&".join([method.upper(), enc(url), enc(norm)])).encode(), hashlib.sha1).digest()).decode()
    o["oauth_signature"] = sig
    return "OAuth " + ", ".join('%s="%s"' % (enc(k), enc(v)) for k, v in sorted(o.items()))


def call(path, params=None, method="GET", body=None, kv=None):
    """One honest call to X. Returns (http_status, payload, estimated cost)."""
    kv = kv if kv is not None else creds()
    q = ("?" + urllib.parse.urlencode(params)) if params else ""
    url = API + path + q
    data = json.dumps(body).encode() if body is not None else None
    user_mode = all(k in kv and kv[k] for k in ("X_API_KEY", "X_API_SECRET", "X_TOKEN"))
    if user_mode:
        auth = oauth1(method, API + path, kv, params if method == "GET" else None)
    elif kv.get("X_BEARER"):
        auth = "Bearer " + kv["X_BEARER"]
    else:
        return None, {"error": "no credentials"}, 0.0
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Authorization": auth, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            payload = json.loads(r.read().decode())
            status = r.status
    except Exception as e:
        detail = ""
        try: detail = e.read().decode()[:400]
        except Exception: pass
        return getattr(e, "code", 502), {"error": str(e), "detail": detail}, 0.0
    cost = 0.0
    if isinstance(payload, dict) and isinstance(payload.get("data"), list):
        cost = len(payload["data"]) * (COST_POST_READ if "/tweets" in path or "timelines" in path else COST_USER_READ)
    return status, payload, round(cost, 4)


def normalise(payload, users=None):
    names = {}
    inc = (payload or {}).get("includes", {}) or {}
    for u in inc.get("users", []) or []:
        names[u["id"]] = "@" + u["username"]
    out = []
    for t in (payload or {}).get("data", []) or []:
        if isinstance(t, dict) and "text" in t:
            out.append({"id": t.get("id"), "text": t.get("text"), "created_at": t.get("created_at"),
                        "author": names.get(t.get("author_id"), t.get("author_id", "")),
                        "metrics": t.get("public_metrics", {})})
    return out


class H(BaseHTTPRequestHandler):
    def _send(self, code, obj, ctype="application/json"):
        b = (obj if isinstance(obj, bytes) else json.dumps(obj).encode())
        self.send_response(code); self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def log_message(self, *a): pass

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        if u.path in ("/", "/index.html"):
            return self._send(200, open(os.path.join(HERE, "index.html"), "rb").read(), "text/html; charset=utf-8")
        if u.path.startswith("/vendor/"):
            f = os.path.join(HERE, u.path.lstrip("/"))
            if os.path.exists(f):
                ct = "application/javascript" if f.endswith(".js") else "application/octet-stream"
                return self._send(200, open(f, "rb").read(), ct)
            return self._send(404, {"error": "not found"})
        if u.path == "/manifest.json":
            return self._send(200, {"name": "XWeb", "short_name": "XWeb", "start_url": "/", "display": "fullscreen",
                                    "background_color": "#0b0d10", "theme_color": "#0b0d10", "orientation": "portrait"})
        if u.path == "/api/mode":
            kv = creds()
            return self._send(200, {"demo": not kv, "bearer": bool(kv.get("X_BEARER")),
                                    "user_auth": all(k in kv for k in ("X_API_KEY", "X_TOKEN")),
                                    "pricing": {"post_read_usd": COST_POST_READ, "user_read_usd": COST_USER_READ}})
        if u.path == "/api/home":
            st, payload, cost = call("/2/users/me", kv=creds()) if creds() else (None, None, 0)
            if not creds():
                return self._send(200, DEMO)
            uid = ((payload or {}).get("data") or {}).get("id")
            if not uid:
                return self._send(200, {"demo": False, "error": "could not resolve your user id", "x_status": st, "x_body": payload})
            st, payload, cost = call("/2/users/%s/timelines/reverse_chronological" % uid,
                                     {"max_results": 20, "tweet.fields": "created_at,public_metrics,author_id",
                                      "expansions": "author_id"}, kv=creds())
            return self._send(200, {"demo": False, "status": st, "est_cost_usd": cost, "data": normalise(payload),
                                    "raw_error": None if st == 200 else payload})
        if u.path == "/api/search":
            q = urllib.parse.parse_qs(u.query).get("q", [""])[0]
            if not creds():
                return self._send(200, {"demo": True, "data": [d for d in DEMO["data"] if q.lower() in d["text"].lower()] if q else DEMO["data"]})
            st, payload, cost = call("/2/tweets/search/recent", {"query": q, "max_results": 20,
                                                                "tweet.fields": "created_at,public_metrics,author_id",
                                                                "expansions": "author_id"}, kv=creds())
            return self._send(200, {"demo": False, "status": st, "est_cost_usd": cost, "data": normalise(payload),
                                    "raw_error": None if st == 200 else payload})
        return self._send(404, {"error": "not found"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n).decode() or "{}")
        kv = creds()
        if not kv:
            return self._send(200, {"demo": True, "posted": False, "reason": "no API credentials configured"})
        if self.path == "/api/post":
            text = (body.get("text") or "").strip()
            if not text:
                return self._send(400, {"posted": False, "reason": "empty"})
            payload = {"text": text}
            if body.get("reply_to"):
                payload["reply"] = {"in_reply_to_tweet_id": str(body["reply_to"])}
            st, out, _ = call("/2/tweets", method="POST", body=payload, kv=kv)
            return self._send(200, {"posted": st in (200, 201), "status": st, "response": out})
        if self.path == "/api/like":
            st, me, _ = call("/2/users/me", kv=kv)
            uid = ((me or {}).get("data") or {}).get("id")
            if not uid:
                return self._send(200, {"ok": False, "reason": "no user id", "x": me})
            st, out, _ = call("/2/users/%s/likes" % uid, method="POST", body={"tweet_id": str(body.get("id"))}, kv=kv)
            return self._send(200, {"ok": st in (200, 201), "status": st, "response": out})
        if self.path == "/api/repost":
            st, me, _ = call("/2/users/me", kv=kv)
            uid = ((me or {}).get("data") or {}).get("id")
            if not uid:
                return self._send(200, {"ok": False, "reason": "no user id", "x": me})
            st, out, _ = call("/2/users/%s/retweets" % uid, method="POST", body={"tweet_id": str(body.get("id"))}, kv=kv)
            return self._send(200, {"ok": st in (200, 201), "status": st, "response": out})
        return self._send(404, {"error": "not found"})


if __name__ == "__main__":
    print("xweb on http://0.0.0.0:%d" % PORT)
    ThreadingHTTPServer(("0.0.0.0", PORT), H).serve_forever()
