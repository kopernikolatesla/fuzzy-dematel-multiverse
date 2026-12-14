import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, sim
rng = np.random.default_rng(7); n, K = 10, 10
for st in ['random', 'hierarchical']:
    Z, lv = sim.gen(4000, n, K, st, .75, rng, keep=True); C, _, _ = sim.pipelines(Z); o0 = sim.outputs(C['P0'])
    sg = np.sign(o0['E']); dis = np.zeros_like(sg, bool)
    for p in ['P1', 'P3', 'P4']: dis |= np.sign(sim.outputs(C[p])['E']) != sg
    dis |= np.sign(sim.outputs_fuzzy(C['P5'])['E']) != sg
    fl = np.zeros_like(sg, float); idx = np.arange(n)
    for k in range(K):
        keep = [e for e in range(K) if e != k]; Zd = sim.SC[lv[:, keep]].mean(1); Zd[:, idx, idx] = 0
        Cd, _, _ = sim.pipelines(Zd); fl += (np.sign(sim.outputs(Cd['P0'])['E']) != sg)
    loo = fl > 0
    print(st, 'precision', (loo[dis]).mean().round(3), 'recall', dis[loo].mean().round(3), 'LOO-sensitive share', loo.mean().round(3))
