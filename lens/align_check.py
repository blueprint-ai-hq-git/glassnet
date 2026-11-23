import base64, json, sys
import numpy as np
sys.path.insert(0, '.')
from lens.align import align_payload

d = json.load(open('app/models/mathall.glassnet'))
before = {k: np.frombuffer(base64.b64decode(v['b64']), dtype=np.float32) for k, v in d['tensors'].items()}
d2 = align_payload(d)
man = d2['__meta__']['alignment']
print("tensors aligned: %d | layers: %d | params: %s" % (man['tensor_count'], man['layer_count'], format(man['param_total'], ',')))
print()
print("canonical order (first 8):")
for e in man['tensors'][:8]:
    print("  %2d  %-12s layer %-2d %-12s %s" % (e['index'], e['name'], e['layer'], e['role'], e['shape']))
print("  ...")
for e in man['tensors'][-3:]:
    print("  %2d  %-12s layer %-2d %-12s %s" % (e['index'], e['name'], e['layer'], e['role'], e['shape']))
after = {k: np.frombuffer(base64.b64decode(v['b64']), dtype=np.float32) for k, v in d2['tensors'].items()}
print()
print("weights identical after alignment:", all(np.array_equal(before[k], after[k]) for k in before))
print("layout before:", list(d['tensors'].keys())[:4])
print("layout after :", list(d2['tensors'].keys())[:4])
json.dump(d2, open('app/models/mathall_aligned.glassnet', 'w'))
import os
print("wrote app/models/mathall_aligned.glassnet (%s bytes)" % format(os.path.getsize('app/models/mathall_aligned.glassnet'), ','))
