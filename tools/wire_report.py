"""Test every wire one at a time, print the report, and draw the map."""
import json, sys
sys.path.insert(0, '.')
from glassnet.api import GlassNet
from glassnet.wire_view import test_every_wire, classify, format_wire_report, draw_wire_map

m = GlassNet('fashion-mnist', seed=0, out_dir='/tmp/wire')
m.train(silent=True)
rows, summary = test_every_wire(m.model, m.X_test, m.y_test)
print(format_wire_report(rows, summary))
path = draw_wire_map(m.model, rows, '/tmp/wire_map.png')
print()
print('picture:', path)
kinds = classify(rows)
json.dump({'summary': summary, 'counts': {k: len(v) for k, v in kinds.items()},
           'rows': rows}, open('/tmp/wire_report.json', 'w'), indent=1)
print('written /tmp/wire_report.json')
