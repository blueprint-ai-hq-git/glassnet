#!/bin/bash
# ACCURACY ARM. Best accuracy so far is 85.75% (concept head with a hidden layer of 64 plus the exclusivity term). One change from
# that base: widen the rule layer from 30 rules to 60. Accuracy is the goal now - the honesty audit already reports what every name
# costs, so we can push accuracy without losing the ability to say which names went bad.
# Bar: beat 85.75%. Honesty is reported alongside, not used as a gate any more (he ruled the detection problem solved).
# No machine paths - this file may be published.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || exit 1
cd "$ROOT" || exit 1
PY="${GLASSNET_PY:-python3}"
OUT="runs/acc_r60"
export GLASSNET_EXCL="${1:-0.5}"
echo "=== accuracy arm: rules 60, concept_hidden 64, exclusivity $GLASSNET_EXCL ==="; date '+%H:%M:%S'
"$PY" -c "
import sys; sys.path.insert(0,'.')
import glassnet.autopilot as ap
from glassnet.api import GlassNet
ap.AUTO_PILOT_DEFAULTS['concept_hidden'] = 64
ap.AUTO_PILOT_DEFAULTS['num_rules'] = 60
m = GlassNet('fashion-mnist', out_dir='$OUT')
m.train(silent=True)
print('TEST ACCURACY: %.2f%%' % (m.accuracy()*100))
rep = m.honesty(verbose=False)
print('honesty marginal %d of %d, conditional %d of %d' % (rep['marginal_honest'], rep['k'], rep['conditional_honest'], rep['k']))
print('params:', sum(p.data.size for p in m.model.parameters()))
"
date '+%H:%M:%S'
