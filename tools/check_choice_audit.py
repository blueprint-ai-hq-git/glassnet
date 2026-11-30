"""Run the choice audit on the shipped configuration and print the numbers.

This is the test that was missing: not "can we print a reason" but "does the printed reason decide the answer". Nothing
here is trained differently from the shipped example - same defaults, same seed - so the number describes the model users
actually get.
"""
import json
import sys

sys.path.insert(0, '.')
import numpy as np

from glassnet.api import GlassNet
from glassnet.choice_audit import audit_choice, format_audit

m = GlassNet('fashion-mnist', seed=0, out_dir='/tmp/choice_audit')
m.train(silent=True)
acc = m.accuracy() * 100
params = sum(p.data.size for p in m.model.parameters())
print('model: %.2f%% held out, %d parameters, %d rules, depth %d, hidden %d'
      % (acc, params, m.model.R, m.model.concept_depth, m.model.concept_hidden))

rows = []
for seed in (0, 1, 2):
    a = audit_choice(m.model, m.X_test, m.y_test, n=500, seed=seed, cited_k=3)
    rows.append(a)
    print()
    print(format_audit(a))

print()
print('ACROSS THREE AUDIT SEEDS (500 examples each):')
for key in ('top1_flip_rate', 'null1_flip_rate', 'topk_flip_rate', 'nullk_flip_rate',
            'single_rule_decided_rate', 'mean_cited_share_of_logit', 'median_margin'):
    vals = [r[key] for r in rows]
    print('  %-28s %.3f  (per seed: %s)' % (key, float(np.mean(vals)),
                                            ', '.join('%.3f' % v for v in vals)))
json.dump({'accuracy': acc, 'params': params, 'rows': rows}, open('/tmp/choice_audit.json', 'w'), indent=1)
print()
print('written /tmp/choice_audit.json')
