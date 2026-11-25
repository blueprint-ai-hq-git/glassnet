import numpy as np
import exp_trace_carry as etc
etc.STEPS = 300
import exp_exclusivity_pressure as m
rng = np.random.default_rng(1)
tr = etc.sample(1, 200, rng) + etc.sample(2, 200, rng)
for mode in ("none", "l1", "topk"):
    net = m.SparseNet(mode)
    m.train_net(net, tr)
    print(mode, "ran; acc", round(net.acc(etc.sample(3, 50, np.random.default_rng(2))), 3))
