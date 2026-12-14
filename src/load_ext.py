import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys, re, numpy as np, openpyxl, docx
def socmed(path):
    wb = openpyxl.load_workbook(path, data_only=True)
    out = []
    for k in range(1, 16):
        ws = wb[f'Expert {k}']; rows = list(ws.iter_rows(values_only=True))
        mats = {}
        for i, r in enumerate(rows):
            for j, v in enumerate(r):
                if isinstance(v, str) and v.startswith('Matrix ['):
                    mats[v[8]] = np.array([[float(rows[i + 1 + a][j + 1 + b] or 0) for b in range(16)] for a in range(16)])
        crisp = np.array([[rows[2 + a][1 + b] for b in range(16)] for a in range(16)], dtype=object)
        out.append((np.stack([mats['L'], mats['M'], mats['U']], -1), crisp))
    agg = wb['Results-Summary by Steps'] if 'Results-Summary by Steps' in wb.sheetnames else wb['Summary of Computation']; rows = list(agg.iter_rows(values_only=True))
    A = np.array([[[float(x) for x in re.findall(r'[\d.]+', rows[4 + a][1 + b])] if rows[4 + a][1 + b] != 'NaN' else [0, 0, 0] for b in range(16)] for a in range(16)])
    return out, A
def water(path):
    d = docx.Document(path); tabs = d.tables
    exp = []
    blocks = []
    for t in tabs:
        cells = [[c.text.strip() for c in row.cells] for row in t.rows]
        blocks.append(cells)
    return blocks
if __name__ == '__main__':
    ex, A = socmed('33e0f849-nw4vgm6v55-2/Data for Mendeley_SOCMED.xlsx')
    Z = np.mean([e[0] for e in ex], 0); idx = np.arange(16); Z[idx, idx] = 0
    print('socmed: mean of experts vs published AFDRM max diff', np.abs(Z - A).max().round(4))
    print('distinct TFNs', sorted({tuple(x) for e in ex for x in e[0].reshape(-1, 3)}))
    print('crisp codes', sorted({str(x) for e in ex for x in e[1].ravel()}))
    b = water('3abbe154-frv6nwf5zr-2/DSL_Supplementary Material.docx')
    print('water tables', len(b), [(len(t), len(t[0])) for t in b][:12])

def water_mats(path):
    b = water(path)
    tfn = lambda s: [float(x) for x in re.findall(r'[\d.]+', s)]
    mats = []
    for g in range(0, 15, 3):
        hdr = sum([t[0][1:] for t in b[g:g + 3]], [])
        rows = [t[i][0] for i in range(1, 72) for t in b[g:g + 1]]
        M = np.array([sum([[tfn(c) for c in b[g + k][i][1:]] for k in range(3)], []) for i in range(1, 72)])
        mats.append((hdr, rows, M))
    return mats, b

def water_experts(path):
    """Four expert matrices (4 x 71 x 71 x 3) and barrier codes from the Mendeley supplementary file."""
    mats, _ = water_mats(path)
    return np.stack([m[2] for m in mats[:4]]), mats[0][0]
