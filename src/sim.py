"""M1: Monte Carlo study of normalization and defuzzification choices in TFN-based fuzzy DEMATEL.
All data synthetic. Reference pipeline P0 = common normalization by the largest row/column sum
of the upper matrix, component-wise total relation, CFCS on T (Lin & Wu 2008; Opricovic & Tzeng 2003)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import numpy as np, itertools, json, sys, time
from scipy.stats import spearmanr, rankdata

SCALES = {'A': np.array([[0, 0, .25], [0, .25, .5], [.25, .5, .75], [.5, .75, 1], [.75, 1, 1]]),  # Li (1999)
          'B': np.array([[0, .1, .3], [.1, .3, .5], [.3, .5, .7], [.5, .7, .9], [.7, .9, 1]]),   # narrower spread
          'C': np.array([[0, 0, 0], [0, .25, .5], [.25, .5, .75], [.5, .75, 1], [.75, 1, 1]])}    # crisp zero for 'no influence'
SC = SCALES['A']


def cfcs(T):  # T: (B, ..., 3) ; min l / max u over each replicate's whole matrix
    l, m, u = T[..., 0], T[..., 1], T[..., 2]
    ax = tuple(range(1, l.ndim))
    lo = l.min(axis=ax, keepdims=True); hi = u.max(axis=ax, keepdims=True)
    d = np.where(hi - lo > 0, hi - lo, 1)
    xl, xm, xr = (l - lo) / d, (m - lo) / d, (u - lo) / d
    xls = xm / (1 + xm - xl); xrs = xr / (1 + xr - xm)
    x = (xls * (1 - xls) + xrs ** 2) / (1 - xls + xrs)
    return lo + x * d


def total(X):  # X: (B,n,n)
    n = X.shape[-1]
    return X @ np.linalg.inv(np.eye(n) - X)


def maxsum(A):  # largest row or column sum, per replicate
    return np.maximum(A.sum(2).max(1), A.sum(1).max(1))[:, None, None]


def outputs(C):
    D, R = C.sum(2), C.sum(1)
    P, E = D + R, D - R
    w = np.sqrt(P ** 2 + E ** 2); w /= w.sum(1, keepdims=True)
    thr = C.mean((1, 2), keepdims=True)
    return dict(P=P, E=E, w=w, A=C > thr)


def outputs_fuzzy(T):  # Lin & Wu (2008): fuzzy D, R; defuzzify D+R and D-R with CFCS
    D, R = T.sum(2), T.sum(1)  # (B,n,3)
    Pf = D + R
    Ef = np.stack([D[..., 0] - R[..., 2], D[..., 1] - R[..., 1], D[..., 2] - R[..., 0]], -1)
    P, E = cfcs(Pf), cfcs(Ef)
    w = np.sqrt(P ** 2 + E ** 2); w /= w.sum(1, keepdims=True)
    C = cfcs(T)
    return dict(P=P, E=E, w=w, A=C > C.mean((1, 2), keepdims=True))


def pipelines(Z):  # Z: (B,n,n,3) aggregated fuzzy direct-relation
    L, M, U = Z[..., 0], Z[..., 1], Z[..., 2]
    out = {}
    k = maxsum(U)
    T0 = np.stack([total(L / k), total(M / k), total(U / k)], -1)
    out['P0'] = cfcs(T0)
    T1 = np.stack([total(L / maxsum(L)), total(M / maxsum(M)), total(U / maxsum(U))], -1)  # separate normalization
    out['P1'] = cfcs(T1)
    kr = U.sum(2).max(1)[:, None, None]  # row-sum-only constant
    out['P2'] = cfcs(np.stack([total(L / kr), total(M / kr), total(U / kr)], -1))
    Zc = cfcs(Z)  # defuzzify first, then crisp DEMATEL
    out['P3'] = total(Zc / maxsum(Zc))
    out['P4'] = (T0 * np.array([1, 4, 1])).sum(-1) / 6  # graded mean integration instead of CFCS
    out['P5'] = T0  # fuzzy D,R then CFCS on D+R and D-R (handled in outputs_fuzzy)
    viol = ((T1[..., 0] > T1[..., 1] + 1e-12) | (T1[..., 1] > T1[..., 2] + 1e-12)).mean((1, 2))
    return out, T0, viol


def gen(B, n, K, struct, sigma, rng, keep=False, sc=None):
    sc = SC if sc is None else sc
    if struct == 'random':
        A = rng.uniform(0, 4, (B, n, n))
    else:  # hierarchical: drivers influence dependents more than the reverse
        h = rng.uniform(0, 1, (B, n, 1))
        A = 4 / (1 + np.exp(-6 * (h - h.transpose(0, 2, 1)))) + rng.normal(0, .3, (B, n, n))
    lv = np.clip(np.rint(A[:, None] + rng.normal(0, sigma, (B, K, n, n))), 0, 4).astype(int)
    idx = np.arange(n); lv[:, :, idx, idx] = 0
    Z = sc[lv].mean(1)  # (B,n,n,3)
    Z[:, idx, idx] = 0
    return (Z, lv) if keep else Z


def rowspear(a, b):
    ra, rb = rankdata(a, axis=1), rankdata(b, axis=1)
    ra -= ra.mean(1, keepdims=True); rb -= rb.mean(1, keepdims=True)
    return (ra * rb).sum(1) / np.sqrt((ra ** 2).sum(1) * (rb ** 2).sum(1))


def compare(o0, o):
    flip = np.sign(o0['E']) != np.sign(o['E'])
    inter = (o0['A'] & o['A']).sum((1, 2)); uni = (o0['A'] | o['A']).sum((1, 2))
    big = np.abs(o0['E']) > 0.05 * np.abs(o0['E']).max(1, keepdims=True)
    ps = np.sort(o0['P'], 1); clear = (ps[:, -1] - ps[:, -2]) > 0.02 * ps[:, -1]
    return dict(mat_flip=(flip & big).any(1).astype(float),
                mat_top=((o0['P'].argmax(1) != o['P'].argmax(1)) & clear).astype(float),
                rho_P=rowspear(o0['P'], o['P']), rho_w=rowspear(o0['w'], o['w']),
                flip_share=flip.mean(1), any_flip=flip.any(1).astype(float),
                top_change=(o0['P'].argmax(1) != o['P'].argmax(1)).astype(float),
                w_mae=np.abs(o0['w'] - o['w']).mean(1), w_max=np.abs(o0['w'] - o['w']).max(1),
                jacc=np.where(uni > 0, inter / np.maximum(uni, 1), 1.0))


def run(B=2000, seed=2027):
    rng = np.random.default_rng(seed)
    rows = []
    for scn, n, K, st, sg in itertools.product(SCALES, [5, 8, 12, 16], [3, 6, 10, 15], ['random', 'hierarchical'], [.5, 1.0]):
        sc = SCALES[scn]
        Z, lv = gen(B, n, K, st, sg, rng, keep=True, sc=sc)
        C, T0, viol = pipelines(Z)
        o0 = outputs(C['P0'])
        Zd = sc[lv[:, 1:]].mean(1); idx = np.arange(n); Zd[:, idx, idx] = 0  # drop one expert, reference pipeline
        Cd, _, _ = pipelines(Zd)
        res = {p: outputs(C[p]) for p in ['P1', 'P2', 'P3', 'P4']}
        res['P5'] = outputs_fuzzy(C['P5']); res['LOO'] = outputs(Cd['P0'])
        for p, o in res.items():
            m = compare(o0, o)
            r = dict(scale=scn, n=n, K=K, struct=st, sigma=sg, pipe=p, **{k: float(v.mean()) for k, v in m.items()},
                     rho_P_p05=float(np.percentile(m['rho_P'], 5)), any_flip_se=float(m['any_flip'].std() / np.sqrt(B)))
            if p == 'P1':
                r['fuzzy_order_violation'] = float(viol.mean())
            rows.append(r)
    return rows


if __name__ == '__main__':
    t = time.time()
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    rows = run(B)
    json.dump(rows, open(os.path.join(ROOT,'results',f'results_B{B}.json'), 'w'), indent=1)
    print('done', len(rows), 'rows', round(time.time() - t, 1), 's')
