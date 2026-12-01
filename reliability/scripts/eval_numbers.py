"""Numbers of the power-map results before calibration, on the 20,000 evaluation points (uniform over the outdoor cells, p^k(x)
at the exact position x), for the first training of each setting.

    python eval_numbers.py

Report: tab:powermap, tab:powermap_p (with the SNR groups), tab:train_density, tab:pk_nontrivial (draft), the numbers of the
'Truth for the network', 'The success probability', 'Effect of the training density' and 'Accuracy and confidence' paragraphs.
"""
import os

import numpy as np
from scipy.stats import spearmanr

from common import DATA, P_R, TOL, folder


def load(f):
    e, t = np.load(os.path.join(DATA, f, 'eval.npz')), np.load(os.path.join(DATA, f, 'truth.npz'))
    best = np.cumsum(-np.sort(-t['q'], 1), 1)[:, :32][e['cell_idx']]          # ceiling of the point's cell
    return e['pk'].astype(float), e['pik'].astype(float), best, np.hypot(*(e['x'] - t['bs'][:2]).T), e['cell_idx']


dm = np.load(os.path.join(DATA, 'rm_simple_street_canyon.npz')); M = dm['P'].shape[1]
s2 = float(np.load(os.path.join(DATA, 'snr15', 'truth.npz'))['s2'])
snr_c = 10 * np.log10(dm['P_empty'].reshape(M, -1)[:, dm['free']].max(0) / s2)  # best-beam SNR of every cell, empty scene
edges = np.percentile(snr_c, [0, 25, 50, 75, 100]); grp_c = np.digitize(snr_c, edges[1:-1])

for sg in (25, 40):
    for noise in (True, False):
        f = folder(sg, 0, noise)
        if not os.path.exists(os.path.join(DATA, f, 'eval.npz')):
            continue
        pk, pik, best, d, ci = load(f)
        print(f'\n######## {f} (evaluation points)')
        for k in (1, 3, 5, 10, 32):
            p = pk[:, k - 1]; q = np.percentile(p, [10, 25, 50, 75, 90])
            print(f'k={k:2d} mean {p.mean():.2f} quantiles {q.round(2).tolist()} X_R {np.mean(p >= P_R - TOL):.2f} '
                  f'p=1 {np.mean(p >= 1 - TOL):.2f} 0.05<p<0.95 {np.mean((p > .05) & (p < .95)):.2f} p=0 {np.mean(p <= TOL):.2f} '
                  f'| best possible: mean {best[:, k - 1].mean():.2f}, X_R {np.mean(best[:, k - 1] >= P_R - TOL):.2f}')
        p3, pi3 = pk[:, 2], pik[:, 2]; g = grp_c[ci]
        for j in range(4):
            m = g == j
            print(f'  SNR {edges[j]:.1f} to {edges[j + 1]:.1f} dB: mean p3 {p3[m].mean():.2f}, in X_R {np.mean(p3[m] >= P_R - TOL):.2f}, '
                  f'p3 = 1 {np.mean(p3[m] >= 1 - TOL):.2f}')
        plug = pi3 >= P_R
        print(f'  within 25 m ({np.sum(d < 25)} points): p3 {p3[d < 25].mean():.3f}, ceiling {best[d < 25, 2].mean():.3f}; '
              f'elsewhere: p3 {p3[d >= 25].mean():.3f}, ceiling {best[d >= 25, 2].mean():.3f}; beyond 75 m: p3 {p3[d >= 75].mean():.2f}, '
              f'ceiling {best[d >= 75, 2].mean():.2f}')
        print(f'  X_R^3 {np.mean(p3 >= P_R - TOL):.3f}, best-possible X_R^3 {np.mean(best[:, 2] >= P_R - TOL):.3f}; Spearman(pi3, p3) '
              f'{spearmanr(pi3, p3)[0]:.3f}; plug-in region {plug.mean():.3f} of P_X, of which outside X_R {np.mean(p3[plug] < P_R - TOL):.3f}')
        e = np.array([0, 15, 30, 45, 60, 75, 90, 112]); b = np.digitize(d, e[1:-1])
        print('  distance bands, p3 / pi3: ' + '  '.join(f'{e[i]}-{e[i + 1]}: {p3[b == i].mean():.2f}/{pi3[b == i].mean():.2f}'
                                                       for i in range(len(e) - 1)))
