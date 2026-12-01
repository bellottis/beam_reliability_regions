"""Analyses of the adaptive number of beams that are not in the notebook (one shared lambda, LTT-FST from lambda = 0, 500 fresh
calibration sets of n = 2000 drawn as in ltt_sionna_adaptive_k_gauss.ipynb with CAL = 'fresh', float64 scores from *_k64.npz).

    python adaptive.py kmax         K = {1..32} + full sweep against K = {1..64}                    (discussion only)
    python adaptive.py map          region map of the ideal rule and of LTT, sigma 25 -> report/figures/powermap_adaptive_regions.png
    python adaptive.py rings        fixed-k sets against rings at the lambda certified by the sets   (tab:adaptive_rings)
    python adaptive.py constraints  rule / sets / sets and rule / rings alpha/G / rings eps          (tab:adaptive_multi)
"""
import os
import sys

import numpy as np
import pandas as pd

from common import (ALPHA, DATA, LAMS_ADAPTIVE as LAMS, M, P_R, REPORT_FIG, TOL, beams_of, folder, hb_pvalues, khat_index,
                    load_k64, ltt_fst)

N_CAL, N_REPS, SEED = 2000, 500, 0
CASES = {'sigma 25, noise': folder(25, 0, True), 'sigma 25, no noise': folder(25, 0, False),
         'sigma 40, noise': folder(40, 0, True), 'sigma 40, no noise': folder(40, 0, False)}
ext = lambda A: np.c_[A, np.ones(len(A))]                     # success of the full sweep = 1


def cal_sets(c, sets=False):
    """N_REPS fresh calibration sets of N_CAL samples, as in the notebook (CAL = 'fresh'): x from the evaluation points, then the
    place of b* in the ranking at x from the truth, Y^k = 1{U < p^k(x)} for all k at once (the exact joint law)."""
    rr = np.random.default_rng(SEED + 2)
    for _ in range(N_REPS):
        i = rr.integers(0, len(c['PK_ev']), N_CAL)
        YK = rr.random(N_CAL)[:, None] < c['PK_ev'][i]
        J = c['Je'][i].astype(int); miss = 1 - np.take_along_axis(ext(YK.astype(float)), J, 1)
        d = dict(J=J, miss=miss, LOSS=P_R * (J < c['nK']) * miss)                          # l_ad, samples x lambdas
        if sets:                                                                            # empirical risks of all fixed-k sets
            d['R_sets'] = P_R * ((c['SK_ev'][i][:, :, None] <= LAMS[None, None]) & ~YK[:, :, None]).mean(0)
        yield d


def setup(f, kmax=32):
    c = load_k64(f, kmax); K = c['K']; nK = len(K)
    if kmax == M:                                             # with K = {1..64} the full sweep is k = 64 itself
        for s in ('SK', 'SK_ev', 'SK_c'):
            c[s][:, -1] = 0.0
    Je = khat_index(c['SK_ev'], LAMS)
    c['fail_e'] = 1 - np.take_along_axis(ext(c['PK_ev']), Je.astype(int), 1)
    c['E_ad'] = P_R * ((Je < nK) * c['fail_e']).mean(0); c['beams'] = beams_of(Je, K).mean(0)
    c['Je'], c['nK'] = Je, nK
    return c


def kmax():
    rows = []
    for kx in (32, 64):
        for name, f in CASES.items():
            c = setup(f, kx); K, nK = c['K'], c['nK']
            hit = c['PK_ev'] >= P_R - TOL; js = np.where(hit.any(1), hit.argmax(1), nK)
            sel = [ltt_fst(hb_pvalues(s['LOSS'].mean(0), N_CAL, ALPHA)) for s in cal_sets(c)]
            v = lambda arr, d: np.mean([d if j is None else arr[j] for j in sel])
            rows.append(dict(K=f'K<={kx}', case=name, ideal_beams=beams_of(js, K).mean(),
                             ideal_risk=P_R * np.mean((js < nK) * (1 - ext(c['PK_ev'])[np.arange(len(js)), js])),
                             ltt_beams=v(c['beams'], M), ltt_outage=np.mean([j is not None and c['E_ad'][j] > ALPHA for j in sel]),
                             lam=np.median([0 if j is None else LAMS[j] for j in sel])))
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f'{x:.3g}'))


def region_map(out=os.path.join(REPORT_FIG, 'powermap_adaptive_regions.png')):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    edges = [0.5, 1.5, 2.5, 3.5, 5.5, 10.5, 20.5, 32.5, 64.5]
    labels = ['1', '2', '3', '4-5', '6-10', '11-20', '21-32', '64 (full sweep)']
    cmap = ListedColormap(list(plt.cm.viridis(np.linspace(0, 0.92, len(labels) - 1))) + [(0.85, 0.15, 0.15, 1)])
    bn = BoundaryNorm(edges, len(labels))
    fig, axs = plt.subplots(2, 2, figsize=(11.5, 8.6), constrained_layout=True)
    for r, (name, f) in enumerate(((k, v) for k, v in CASES.items() if k.startswith('sigma 25'))):
        c = setup(f); K, nK = c['K'], c['nK']
        sel = [ltt_fst(hb_pvalues(s['LOSS'].mean(0), N_CAL, ALPHA)) for s in cal_sets(c)]
        jm =int(np.median([-1 if j is None else j for j in sel]))
        hc = c['PK_c'] >= P_R - TOL
        maps = {'kstar': beams_of(np.where(hc.any(1), hc.argmax(1), nK), K), 'ltt': beams_of(khat_index(c['SK_c'], LAMS)[:, jm], K)}
        titles = {'kstar': r'ideal $k^\star(x)$ (needs the truth)', 'ltt': rf'LTT-FST $\hat k(x)$, $\hat\lambda = {LAMS[jm]:.1e}$'}
        for a, key in zip(axs[r], ('kstar', 'ltt')):
            v = maps[key]; sc = a.scatter(*c['cells'].T, c=v, cmap=cmap, norm=bn, s=4, marker='s')
            a.plot(*c['bs'][:2], 'w^', ms=9, mec='k'); a.set_aspect('equal'); a.set_xticks([]); a.set_yticks([])
            a.set_title(f"{'noise 15 dB' if name.endswith(', noise') else 'no noise'}: {titles[key]}\nmean {v.mean():.1f} beams, full sweep in {np.mean(v == M):.0%} of the cells",
                        fontsize=10)
    cb = fig.colorbar(sc, ax=axs, shrink=0.6, ticks=[(edges[i] + edges[i + 1]) / 2 for i in range(len(labels))])
    cb.ax.set_yticklabels(labels); cb.set_label(r'number of beams $\hat k(x)$ (region)')
    fig.savefig(out, dpi=150); print('saved', out)


def rings(lam=0.00196):
    c = setup(CASES['sigma 25, noise']); j = int(np.argmin(np.abs(LAMS - lam))); nK = c['nK']
    inc = c['SK_ev'] <= LAMS[j]; kk = np.where(c['Je'][:, j] < nK, c['Je'][:, j] + 1, M); fail = c['fail_e'][:, j]
    rows = []
    for k in range(1, nK + 1):
        ring = kk == k
        rows.append({'k': k, 'share of Xhat^k': inc[:, k - 1].mean(),
                     'fail rate in Xhat^k': np.mean(1 - c['PK_ev'][inc[:, k - 1], k - 1]) if inc[:, k - 1].any() else np.nan,
                     'R_k': P_R * np.mean(inc[:, k - 1] * (1 - c['PK_ev'][:, k - 1])), 'share of ring': ring.mean(),
                     'fail rate in ring': np.mean(fail[ring]) if ring.any() else np.nan, 'ring risk': P_R * np.mean(ring * fail)})
    d = pd.DataFrame(rows)
    print(f'lambda = {LAMS[j]:.2e}, sigma 25, noise')
    print(d[d.k.isin([5, 12, 16, 32])].to_string(index=False, float_format=lambda x: f'{x:.3f}'))
    print(f"max_k R_k = {d.R_k.max():.4f}; R_ad = sum of the ring risks = {d['ring risk'].sum():.4f}")


GROUPS = [(1, 1), (2, 2), (3, 3), (4, 5), (6, 10), (11, 20), (21, 32)]


def constraints():
    rows = []
    for name, f in CASES.items():
        c = setup(f); nK = c['nK']
        inc_ev = c['SK_ev'][:, :, None] <= LAMS[None, None]
        R_k = P_R * (inc_ev * (1 - c['PK_ev'])[:, :, None]).mean(0)                                  # k x lambdas
        eps = ALPHA / P_R
        sel = {k: [] for k in ('rule', 'sets', 'sets and rule', 'rings alpha/G', 'rings eps')}
        for s in cal_sets(c, sets=True):
            kk = np.where(s['J'] < nK, s['J'] + 1, M)
            ING = [(kk >= a) & (kk <= b) for a, b in GROUPS]
            LJ = [P_R * m * s['miss'] for m in ING]                                                  # joint ring risks
            LC = [m * s['miss'] + eps * (1 - m) for m in ING]                                        # conditional, in [0, 1]
            p_ad = hb_pvalues(s['LOSS'].mean(0), N_CAL, ALPHA); p_sets = hb_pvalues(s['R_sets'], N_CAL, ALPHA).max(0)
            sel['rule'].append(ltt_fst(p_ad)); sel['sets'].append(ltt_fst(p_sets))
            sel['sets and rule'].append(ltt_fst(np.maximum(p_ad, p_sets)))
            sel['rings alpha/G'].append(ltt_fst(np.max([hb_pvalues(L.mean(0), N_CAL, ALPHA / len(GROUPS)) for L in LJ], 0)))
            sel['rings eps'].append(ltt_fst(np.max([hb_pvalues(L.mean(0), N_CAL, eps, B=1.0) for L in LC], 0)))
        for meth, js in sel.items():
            v = lambda arr, d: np.mean([d if j is None else arr[j] for j in js])
            rows.append(dict(case=name, constraints=meth, beams=v(c['beams'], M), R_ad=v(c['E_ad'], 0.0),
                             outage_rule=np.mean([j is not None and c['E_ad'][j] > ALPHA for j in js]),
                             outage_sets=np.mean([j is not None and R_k[:, j].max() > ALPHA for j in js]),
                             same_lambda_as_rule=np.mean([a == b for a, b in zip(sel['rule'], js)]),
                             empty=np.mean([j is None for j in js])))
    out = pd.DataFrame(rows); print(out.to_string(index=False, float_format=lambda x: f'{x:.3g}'))
    out.to_csv(os.path.join(DATA, 'ltt_adaptive_k64', 'constraints.csv'), index=False)


if __name__ == '__main__':
    {'kmax': kmax, 'map': region_map, 'rings': rings, 'constraints': constraints}[sys.argv[1]]()
