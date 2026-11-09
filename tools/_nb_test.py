
import json, os, sys, io, contextlib, re
os.environ["HF_TOKEN"] = os.environ.get("HF_TOKEN", "")
nb = json.load(open("notebooks/glassnet_look_inside.ipynb"))
cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
g = {}
for i, c in enumerate(cells, 1):
    src = "".join(c["source"])
    if src.strip().startswith("!pip"):
        print(f"[cell {i}] skipped pip"); continue
    print(f"\n[cell {i}] ---")
    try:
        exec(compile(src, f"cell{i}", "exec"), g)
    except Exception as e:
        print(f"FAILED cell {i}: {type(e).__name__}: {e}")
        sys.exit(1)
print("\nNOTEBOOK RAN END TO END: OK")
