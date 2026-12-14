import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys, io, contextlib
import numpy as np, load_ext, case_selerio as rc
ex, A = load_ext.socmed(os.path.join(ROOT,'data','socmed_v3','Data for Mendeley_SOCMED.xlsx'))
codes = np.array([[[0 if x is None else int(x) for x in row] for row in e[1]] for e in ex])
SC = {'Buyukozkan-Cifci (v3 main)': [[0,.1,.2],[.2,.3,.4],[.4,.5,.6],[.6,.7,.8],[.8,.9,1]],
      'Tseng 2011': [[0,.1,.3],[.1,.3,.5],[.3,.5,.7],[.5,.7,.9],[.7,.9,1]],
      'Wu-Lee 2007 / Li': [[0,0,.25],[0,.25,.5],[.25,.5,.75],[.5,.75,1],[.75,1,1]]}
labels = [f'SMR{i}' for i in range(1, 17)]
print('v3 fuzzy matrices == codes mapped to v3 scale:', np.abs(np.array(SC['Buyukozkan-Cifci (v3 main)'])[codes] - np.stack([e[0] for e in ex]))[:, ~np.eye(16, dtype=bool)].max())
for name, s in SC.items():
    rc.analyse(f'Social media roles v3, scale {name}', np.array(s)[codes], labels)
