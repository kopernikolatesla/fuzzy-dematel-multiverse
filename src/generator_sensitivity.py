import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, itertools, json, sim
rng = np.random.default_rng(2029); B = 2000; sc = sim.SCALES['A']
def gen(n, K, sg, slope, noise):
    h = rng.uniform(0, 1, (B, n, 1)); A = 4 / (1 + np.exp(-slope * (h - h.transpose(0, 2, 1)))) + rng.normal(0, noise, (B, n, n))
    lv = np.clip(np.rint(A[:, None] + rng.normal(0, sg, (B, K, n, n))), 0, 4).astype(int); idx = np.arange(n); lv[:, :, idx, idx] = 0
    Z = sc[lv].mean(1); Z[:, idx, idx] = 0; return Z, lv
res = []
for slope, noise in [(6, .3), (3, .3), (12, .3), (6, .15), (6, .6)]:
    acc = {p: [] for p in ['LOO', 'P1', 'P3', 'P4', 'P5']}; top = {p: [] for p in acc}
    for n, K, sg in itertools.product([5, 8, 12, 16], [3, 6, 10, 15], [.5, 1.0]):
        Z, lv = gen(n, K, sg, slope, noise); C, _, _ = sim.pipelines(Z); o0 = sim.outputs(C['P0']); idx = np.arange(n)
        Zd = sc[lv[:, 1:]].mean(1); Zd[:, idx, idx] = 0; Cd, _, _ = sim.pipelines(Zd)
        outs = {'LOO': sim.outputs(Cd['P0']), 'P1': sim.outputs(C['P1']), 'P3': sim.outputs(C['P3']), 'P4': sim.outputs(C['P4']), 'P5': sim.outputs_fuzzy(C['P5'])}
        for p, o in outs.items():
            m = sim.compare(o0, o); acc[p].append(m['any_flip'].mean()); top[p].append(m['top_change'].mean())
    r = dict(slope=slope, noise=noise, **{f'flip_{p}': round(100 * float(np.mean(v)), 1) for p, v in acc.items()}, **{f'top_{p}': round(100 * float(np.mean(v)), 1) for p, v in top.items()})
    res.append(r); print(r)
json.dump(res, open(os.path.join(ROOT,'results','sens.json'), 'w'), indent=1)
