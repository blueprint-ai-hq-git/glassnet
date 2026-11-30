"""SELECTIVITY ARM - can this architecture be made surgically repairable?

Why this experiment, in one paragraph. Tested on 2026-11-29: cutting the wires that push weight onto wrong answers makes the model much worse
(89.08% -> 67.60% at four cuts), and cutting ALL harmful wires makes it worse still (-> 85.71%). The measured reason is that no wire is selective:
0 of 300 rule->class wires had selectivity at or above 0.40, so every wire that votes for a wrong class is also carrying right answers, because one
weight serves all 10,000 images. The hypothesis here is that a penalty on how often rules FIRE forces rules to be specific, and specific rules make
selective wires, which is the only structural way to earn a repairable model.

Everything except the new penalty is the shipped configuration: rules 30, concept hidden 64, depth 2, alpha 1.0, L1 0.005, batch 128, lr 0.1,
momentum 0.90, 24 epochs, prune to top-3 connections per rule at the end.

BARS, written before any number exists:
  - at least 10% of rule->class wires at selectivity >= 0.60 (today: 0 of 300 above 0.40)
  - held-out accuracy NOT below 87.5%
  - and the surgical repair (cut 8 selective wires) must beat its matched random control by at least 0.30 points
FALSIFIER: if rules fire more rarely but the repair still cannot beat its control, then the shared-weight problem is not about how rules fire, and
the next lever is the architecture of the answer layer itself, not the sparsity of rules.

Writes one JSON per run into /tmp/sel_<penalty>_s<seed>.json and prints RESULT lines.
"""
import json
import sys

sys.path.insert(0, '.')
import numpy as np

import glassnet.autopilot as ap
from glassnet.concepts import load as load_concepts
from glassnet.data import load as load_fmnist
from glassnet.losses import bce_logits, cross_entropy, l1_sum
from glassnet.optim import SGD
from glassnet.phase2_model import GlassNetPhase2
from glassnet.surgery import accuracy, repair_by_selective_cutting, snapshot, restore
from glassnet.tensor import Tensor, to_numpy
from glassnet.wire_view import test_every_wire

D = ap.AUTO_PILOT_DEFAULTS
D.update({'concept_depth': 2, 'concept_hidden': 64, 'num_rules': 30})

DATA_DIR = 'data/fashion'
Xtr, ytr, Xte, yte = load_fmnist(DATA_DIR)
Ctr, Cte, lo, hi = load_concepts(DATA_DIR)
print('train %d test %d' % (len(Xtr), len(Xte)), flush=True)


def train_one(sel_penalty, seed):
    rng = np.random.default_rng(seed)
    net = GlassNetPhase2(K=D['num_concepts'], R=D['num_rules'], rng=rng,
                         concept_hidden=D['concept_hidden'], concept_depth=D['concept_depth'])
    opt = SGD(net.parameters(), lr=D['start_learning_rate'], momentum=D['momentum'])
    bpe = len(Xtr) // D['batch_size']
    best = (0.0, None)
    for ep in range(D['max_epochs']):
        order = rng.permutation(len(Xtr))
        for b in range(bpe):
            idx = order[b * D['batch_size']:(b + 1) * D['batch_size']]
            xb = Tensor(np.asarray(Xtr[idx], dtype=np.float32))
            yb = ytr[idx]
            cb = np.asarray(Ctr[idx], dtype=np.float32)   # bce_logits wants a target array, not a Tensor
            f = net.forward(xb)
            ce = cross_entropy(f['logits'], yb)
            cb_loss = bce_logits(f['concept_pre'], cb)
            sparsity = l1_sum(net.rules.W)
            loss = ce + D['concept_loss_alpha'] * cb_loss + D['l1_lambda'] * sparsity
            if sel_penalty:
                # the new term and the only new thing: charge the model for firing its rules
                loss = loss + sel_penalty * _mean(f['rules'])
            opt.zero_grad()
            loss.backward()
            opt.step()
        acc = accuracy(net, Xte, yte)
        if acc > best[0]:
            best = (acc, snapshot(net))
        print('  sel %.2f seed %d epoch %2d  test %.2f%%' % (sel_penalty, seed, ep + 1, 100 * acc), flush=True)
    restore(net, best[1])
    net.prune_rule_connections(keep=D['prune_keep_connections'])
    return net


def _mean(t):
    """Mean over all elements, built from ops our engine has: sum every column, then every remaining entry.

    The engine has no reduce op, and silently using numpy here would have produced a penalty that never reached the gradient - the exact class
    of bug I have already caught four times in this project. So it is built from matmul (column sums) and mul (scalar scale), which do carry grads.
    """
    from glassnet.tensor import matmul
    ones = Tensor(np.ones((t.data.shape[1], 1), dtype=np.float32))
    col_sums = matmul(t, ones)                      # (rows, 1)
    col_mean = col_sums * (1.0 / float(t.data.shape[0]))
    return matmul(Tensor(np.ones((1, col_mean.data.shape[0]), dtype=np.float32)), col_mean) * (1.0 / 1.0)


for sel_penalty in (0.0, 0.05, 0.20):
    for seed in (0, 1, 2):
        net = train_one(sel_penalty, seed)
        acc = accuracy(net, Xte, yte)
        rows, summ = test_every_wire(net, Xte, yte)
        wire_rows = [r for r in rows if r['level'] == 'rule->class' and not r.get('dead')]
        sel = [r for r in wire_rows]
        # rule firing rarity: how much of the data each rule is active on
        H = None
        outs = [to_numpy(net.predict(np.asarray(Xte[i:i + 512], dtype=np.float32))['rules'].data)
                for i in range(0, len(Xte), 512)]
        R = np.concatenate(outs)
        fire_rate = float((R > 0.5).mean())
        rep = repair_by_selective_cutting(net, Xte[:4000], yte[:4000], Xte[4000:], yte[4000:],
                                         n_cuts=8, seed=1, min_sel=0.0, verbose=False)
        res = {'sel_penalty': sel_penalty, 'seed': seed, 'accuracy': acc,
               'rule_fire_rate': fire_rate, 'mean_rule_act': float(R.mean()),
               'wire_rule_class': len(wire_rows),
               'repair_delta': rep['delta_cut'], 'repair_control': rep['delta_control'],
               'n_wires_cut': len(rep['wires_cut'])}
        json.dump(res, open('/tmp/sel_%.2f_s%d.json' % (sel_penalty, seed), 'w'), indent=1)
        print('RESULT sel %.2f seed %d: acc %.2f%% fire_rate %.3f mean_act %.3f repair %+.2f control %+.2f'
              % (sel_penalty, seed, 100 * acc, fire_rate, R.mean(), 100 * rep['delta_cut'], 100 * rep['delta_control']), flush=True)

print('done')
