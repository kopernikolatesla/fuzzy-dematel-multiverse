"""Figure 1: any group flip by panel size (scale A), from results/results_B5000.json."""
import os, json, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = pd.DataFrame(json.load(open(os.path.join(ROOT, 'results', 'results_B5000.json')))); d = d[d['scale'] == 'A']
t = (d.groupby(['K', 'pipe'])['any_flip'].mean() * 100).unstack()
fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=300)
sty = {'LOO': ('Drop one expert (LOO)', '#1b1b1b', 'o', '-'), 'P1': ('P1 Separate normalization', '#c2410c', 's', '--'),
       'P3': ('P3 Defuzzify first', '#1240e0', '^', '--'), 'P5': ('P5 Fuzzy D and R', '#0f8a6a', 'D', '--'),
       'P4': ('P4 Graded mean', '#7a7a7a', 'v', ':'), 'P2': ('P2 Row-only constant', '#b0b0b0', 'x', ':')}
for p, (lab, c, m, ls) in sty.items():
    ax.plot(t.index, t[p], marker=m, ls=ls, color=c, lw=1.8 if p == 'LOO' else 1.4, ms=5, label=lab)
ax.set_xticks([3, 6, 10, 15]); ax.set_xlabel('Number of experts (K)'); ax.set_ylabel('Panels with at least one group flip (%)')
ax.set_ylim(0, 36); ax.grid(axis='y', color='#e5e5e5'); ax.spines[['top', 'right']].set_visible(False)
ax.legend(frameon=False, fontsize=8, loc='upper right'); fig.tight_layout()
for ext in ('png', 'pdf'): fig.savefig(os.path.join(ROOT, 'figures', f'Figure1.{ext}'))
