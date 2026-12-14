"""Extra analyses for the review: truth recovery, check precision/recall over the design, threshold sensitivity."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import numpy as np, itertools, json, time, sim
B = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
rng = np.random.default_rng(2028)
def gen_truth(B, n, K, st, sg, sc):
    if st == 'random': A = rng.uniform(0, 4, (B, n, n))
    else:
        h = rng.uniform(0, 1, (B, n, 1)); A = 4 / (1 + np.exp(-6 * (h - h.transpose(0, 2, 1)))) + rng.normal(0, .3, (B, n, n))
    idx = np.arange(n); A = np.clip(A, 0, 4); A[:, idx, idx] = 0
    lv = np.clip(np.rint(A[:, None] + rng.normal(0, sg, (B, K, n, n))), 0, 4).astype(int); lv[:, :, idx, idx] = 0
    Z = sc[lv].mean(1); Z[:, idx, idx] = 0
    X = A / sim.maxsum(A); T = sim.total(X); Et = T.sum(2) - T.sum(1)   # latent truth, crisp DEMATEL
    return Z, lv, Et
rows = []
t0 = time.time()
for scn, n, K, st, sg in itertools.product(sim.SCALES, [5, 8, 12, 16], [3, 6, 10, 15], ['random', 'hierarchical'], [.5, 1.0]):
    sc = sim.SCALES[scn]; Z, lv, Et = gen_truth(B, n, K, st, sg, sc); idx = np.arange(n)
    C, _, _ = sim.pipelines(Z)
    outs = {p: sim.outputs(C[p]) for p in ['P0', 'P1', 'P2', 'P3', 'P4']}; outs['P5'] = sim.outputs_fuzzy(C['P5'])
    st_t = np.sign(Et); r = dict(scale=scn, n=n, K=K, struct=st, sigma=sg)
    for p, o in outs.items():  # truth recovery: share of criteria whose group matches the latent truth
        r['truth_' + p] = float((np.sign(o['E']) == st_t).mean()); r['truthall_' + p] = float((np.sign(o['E']) == st_t).all(1).mean())
    g0 = np.sign(outs['P0']['E']); flag = np.zeros_like(g0, bool)
    for p in ['P1', 'P3', 'P4', 'P5']: flag |= np.sign(outs[p]['E']) != g0
    loo = np.zeros_like(g0)
    for k in range(K):
        Zd = sc[np.delete(lv, k, 1)].mean(1); Zd[:, idx, idx] = 0
        Cd, _, _ = sim.pipelines(Zd); loo += np.sign(sim.outputs(Cd['P0'])['E']) != g0
    L = loo > 0
    r.update(flag_share=float(flag.mean()), loo_share=float(L.mean()), tp=int((flag & L).sum()), fp=int((flag & ~L).sum()), fn=int((~flag & L).sum()),
             truth_flagged=float((g0 == st_t)[flag].mean()) if flag.any() else None, truth_unflagged=float((g0 == st_t)[~flag].mean()))
    E0 = outs['P0']['E']; mx = np.abs(E0).max(1, keepdims=True)
    for p in ['P1', 'P3', 'P4', 'P5']:
        fl = np.sign(outs[p]['E']) != g0
        for c in (0.02, 0.05, 0.10): r[f'mat{int(c*100)}_{p}'] = float((fl & (np.abs(E0) > c * mx)).any(1).mean())
    rows.append(r)
json.dump(rows, open(os.path.join(ROOT,'results',f'review_B{B}.json'), 'w'), indent=1); print('done', len(rows), round(time.time() - t0), 's')
