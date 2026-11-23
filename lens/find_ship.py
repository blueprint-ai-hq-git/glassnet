import glob, os, numpy as np, json
found = []
for f in glob.glob("lens/runs/*.npz") + glob.glob("app/models/*.npz") + glob.glob("runs/**/*.npz", recursive=True):
    try:
        d = np.load(f, allow_pickle=True)
        if "__meta__" in d.files:
            m = json.loads(str(d["__meta__"]))
            if isinstance(m, dict) and "concepts" in m:
                found.append((f, len(m["concepts"]), os.path.getsize(f)))
    except Exception:
        pass
print("valid api.py ships (with concepts):", len(found))
for f, k, sz in found[:6]:
    print("  %-52s concepts %-4d %8.1f KB" % (f, k, sz/1024))
if not found:
    print("  none - every checkpoint on disk is a plain parameter dump without concept metadata")
