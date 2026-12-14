import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json, sim, load_ext
def analyse(name, E, labels):
    K, n = E.shape[0], E.shape[1]; idx = np.arange(n)
    def agg(Es):
        Z = Es.mean(0).copy(); Z[idx, idx] = 0; return Z[None]
    C, T0, viol = sim.pipelines(agg(E))
    res = {p: sim.outputs(C[p]) for p in ['P0', 'P1', 'P2', 'P3', 'P4']}; res['P5'] = sim.outputs_fuzzy(C['P5'])
    g0 = np.sign(res['P0']['E'][0]); P0 = res['P0']['P'][0]
    print(f'\n== {name}: n={n}, K={K}; P1 invalid TFN share {viol[0]:.4f}')
    flag = np.zeros(n, bool)
    for p, o in res.items():
        if p == 'P0': continue
        fl = np.sign(o['E'][0]) != g0; flag |= fl if p != 'P2' else False
        top = np.argsort(-o['P'][0])[:3]
        print(f'  {p}: group flips {[labels[i] for i in np.where(fl)[0]]}; top3 {[labels[i] for i in top]}; rho {np.corrcoef(np.argsort(np.argsort(P0)), np.argsort(np.argsort(o["P"][0])))[0,1]:.3f}')
    loo = np.zeros(n)
    for k in range(K):
        Ck, _, _ = sim.pipelines(agg(np.delete(E, k, 0)))
        loo += np.sign(sim.outputs(Ck['P0'])['E'][0]) != g0
    loo /= K
    print('  P0 top3', [labels[i] for i in np.argsort(-P0)[:3]], ' cause', [labels[i] for i in np.where(g0 > 0)[0]])
    print('  pipeline-flagged:', [(labels[i], round(float(res['P0']['E'][0][i]), 3), round(float(loo[i]), 2)) for i in np.where(flag)[0]])
    print('  LOO-sensitive (any removal flips):', [(labels[i], round(float(loo[i]), 2)) for i in np.where(loo > 0)[0]])
    print(f'  flagged: {flag.sum()}  LOO-sensitive: {(loo>0).sum()}  overlap: {(flag & (loo>0)).sum()}  LOO flip rate flagged {loo[flag].mean() if flag.any() else float("nan"):.2f} vs others {loo[~flag].mean():.3f}')
if __name__ == '__main__':
    ex, A = load_ext.socmed(os.path.join(ROOT,'data','socmed_v2','Data for Mendeley_SOCMED.xlsx'))
    analyse('Social media roles (Selerio et al. 2022, data v2)', np.stack([e[0] for e in ex]), [f'SMR{i}' for i in range(1, 17)])
    analyse('Urban water barriers (Selerio et al. 2021)', load_ext.water_experts(os.path.join(ROOT,'data','urban_water','DSL_Supplementary Material.docx'))[0], load_ext.water_experts(os.path.join(ROOT,'data','urban_water','DSL_Supplementary Material.docx'))[1])
