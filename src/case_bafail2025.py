import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, sim, json
T5 = """0,0,0|.639,.889,1|.139,.389,.639|.611,.861,1|.667,.917,1|.694,.944,1|.028,.278,.528|.667,.917,1
.667,.917,1|0,0,0|.583,.833,1|.611,.861,1|.639,.889,1|.611,.861,1|.111,.361,.611|.694,.944,1
.667,.917,1|.139,.389,.639|0,0,0|.694,.944,1|.611,.861,1|.639,.889,1|.111,.361,.611|.611,.861,1
.611,.861,1|.639,.889,1|.667,.917,1|0,0,0|.639,.889,1|.167,.389,.639|.056,.222,.472|.583,.833,1
.694,.944,1|.639,.889,1|.028,.083,.333|.556,.806,1|0,0,0|.611,.861,1|.611,.861,1|.111,.361,.611
.111,.361,.611|.583,.833,1|.556,.806,1|.639,.889,1|.611,.861,1|0,0,0|.583,.833,1|.528,.778,1
.111,.361,.611|.667,.917,1|0,.111,.361|.139,.389,.639|.583,.833,1|.639,.889,1|0,0,0|.083,.306,.556
.639,.889,1|.694,.944,1|.583,.833,1|.556,.806,1|.583,.833,1|.556,.806,1|.056,.278,.528|0,0,0"""
Z = np.array([[[float(v) for v in c.split(',')] for c in r.split('|')] for r in T5.splitlines()])[None]
C, T0, viol = sim.pipelines(Z)
print('k (max row/col sum of U) =', sim.maxsum(Z[..., 2]).ravel(), ' spectral radius X^u =', np.abs(np.linalg.eigvals(Z[0, ..., 2] / sim.maxsum(Z[..., 2])[0])).max())
print('T0 upper entries range', T0[0, ..., 2].min().round(3), T0[0, ..., 2].max().round(3))
res = {p: sim.outputs(C[p]) for p in ['P0', 'P1', 'P2', 'P3', 'P4']}; res['P5'] = sim.outputs_fuzzy(C['P5'])
pub_E = np.array([-.029, -.051, .593, -.294, -.648, -.109, .337, .201]); pub_P = np.array([6.924, 7.387, 6.307, 7.048, 7.111, 7.167, 5.168, 6.945])
print('crisp T P0 row1', C['P0'][0, 0].round(3), ' published 0.366 0.491 0.355 0.486 0.509 0.485 0.295 0.46')
for p, o in res.items():
    E, P = o['E'][0], o['P'][0]
    print(p, 'groups', ''.join('C' if e > 0 else 'E' for e in E), ' D-R', E.round(3), ' rank D+R', (np.argsort(-P) + 1))
print('published groups', ''.join('C' if e > 0 else 'E' for e in pub_E), ' rank', np.argsort(-pub_P) + 1)
