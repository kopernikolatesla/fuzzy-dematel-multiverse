import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, sim
T3 = """0 VH H VH H H NO VH VH VH NO H H VH VH H
NO 0 NO NO NO NO NO NO NO NO NO NO NO VH VH VL
VL VL 0 VH NO NO H VH VH VH VL H H NO NO NO
VH H L 0 L L VH VH VH VH VH VH H L H H
L L VH VH 0 VH H L L VL NO VL L NO VL L
L L VH VH VH 0 H VL VL VL NO L L NO VL L
NO NO H NO NO NO 0 VH VH VH NO H H NO H H
NO NO H H NO NO H 0 VH VH NO H VH NO VH VH
L VL NO L VL VL VH VH 0 VH NO VH H NO H VH
VL VL VL H VL VL VH VH VH 0 VL H H NO VH VH
NO NO H L NO NO L L L VL 0 H H NO NO NO
L H H H VL VL VH VH VH VH VL 0 H VL H VH
L L VL L NO NO L VH VH VH NO H 0 NO H VH
VL VH NO NO NO NO NO NO NO NO NO NO NO 0 H NO
H VH NO L NO NO NO NO NO NO NO NO NO VL 0 VL
NO NO NO L NO NO VH VH VH VH NO L H L L 0"""
code = {'0': 0, 'NO': 0, 'VL': 1, 'L': 2, 'H': 3, 'VH': 4}
lv = np.array([[code[x] for x in r.split()] for r in T3.splitlines()])
assert lv.shape == (16, 16)
names = 'NC PS NOA NOM NOD NODD NMSC NOC NCC ATFD NOP NIC CM NOPM PUC NMR'.split()
for scn in ['A', 'C']:
    Z = sim.SCALES[scn][lv][None].copy(); idx = np.arange(16); Z[0, idx, idx] = 0
    C, T0, viol = sim.pipelines(Z)
    res = {p: sim.outputs(C[p]) for p in ['P0', 'P1', 'P2', 'P3', 'P4']}; res['P5'] = sim.outputs_fuzzy(C['P5'])
    print('scale', scn, 'fuzzy order violations P1:', viol[0].round(4))
    g0 = np.sign(res['P0']['E'][0])
    for p, o in res.items():
        E, P = o['E'][0], o['P'][0]
        fl = [names[i] for i in np.where(np.sign(E) != g0)[0]]
        print(' ', p, 'groups', ''.join('C' if e > 0 else 'E' for e in E), 'flips vs P0:', fl, 'top:', names[P.argmax()])
    E0 = res['P0']['E'][0]; print('  P0 D-R', dict(zip(names, E0.round(3))))
