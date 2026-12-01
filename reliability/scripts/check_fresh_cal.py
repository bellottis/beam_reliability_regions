"""Is the outage of the k = 3 notebook (ltt_sionna_powermap_gauss.ipynb) affected by drawing every calibration set from the
same reservoir of 20,000 samples? The notebook subsamples n = 2000 without replacement from one reservoir, so all its sets
share the reservoir's own sampling error. Here the same procedures are run on

    reservoir  n = 2000 without replacement from pool.npz (as in the notebook)
    fresh      n = 2000 positions with replacement from the 20,000 evaluation points, Y ~ Bernoulli(p^3(x)) drawn anew

In the fresh scheme the expected loss of a calibration sample is exactly the true risk used for the outage (the mean over the
evaluation points), so its outage is the exact one, up to Monte Carlo error.

    python check_fresh_cal.py      -> DATA/ltt_fresh_check/fresh_vs_reservoir.csv
"""
import os

import numpy as np
import pandas as pd

from common import DATA, DELTA, P_R, TOL, folder, hb_pvalues, ltt_fst

K, N_CAL, N_REPS, K_BONF = 3, 2000, 2000, 10
LAMS = np.round(np.arange(0, 0.7001, 0.0025), 4)
ALPHAS = [0.06, 0.08, 0.10, 0.12, 0.15]
CASES = {'sigma 25, noise': folder(25, 0, True), 'sigma 25, no noise': folder(25, 0, False),
         'sigma 40, noise': folder(40, 0, True), 'sigma 40, no noise': folder(40, 0, False)}


def load(f):
    L = lambda n: dict(np.load(os.path.join(DATA, f, f'{n}.npz')))
    pool, ev, cv = L('pool'), L('eval'), L('cval')
    hit = lambda d: (d['rank'][:, :K].astype(int) == d['best'][:, None]).any(1).astype(float)
    c = dict(D_res=(1 - pool['pik'][:, K - 1].astype(float))[:, None] <= LAMS, Y=hit(pool),
             D_ev=(1 - ev['pik'][:, K - 1].astype(float))[:, None] <= LAMS, p_ev=ev['pk'][:, K - 1].astype(float))
    p, D = c['p_ev'], c['D_ev']
    c['E_lbar'] = (P_R * D * (1 - p)[:, None] + (1 - P_R) * ~D * p[:, None]).mean(0)
    d = p >= P_R - TOL
    c['C'] = np.mean(np.where(d, P_R * (1 - p), (1 - P_R) * p))
    c['R_true'] = c['E_lbar'] - c['C']
    # setup set: lambda_lo and the Bonferroni grid, as in the notebook
    Dv = (1 - cv['pik'][:, K - 1].astype(float))[:, None] <= LAMS; Yv = hit(cv)
    Rv = (P_R * Dv * (1 - Yv)[:, None] + (1 - P_R) * ~Dv * Yv[:, None]).mean(0)
    j_lo = int(np.argmin(Rv)); up = np.flatnonzero((np.arange(len(LAMS)) > j_lo) & (Rv >= 0.10))
    c['j_bonf'] = np.unique(np.round(np.linspace(j_lo, int(up[0]) if len(up) else len(LAMS) - 1, K_BONF)).astype(int))
    c['seq'] = np.arange(j_lo, len(LAMS))
    return c


def lbar_mean(D, Y):
    return (P_R * D * (1 - Y)[:, None] + (1 - P_R) * ~D * Y[:, None]).mean(0)


def select(c, Rl, a):
    p = hb_pvalues(Rl, N_CAL, a)
    f = ltt_fst(p[c['seq']]); ok = c['j_bonf'][p[c['j_bonf']] <= DELTA / len(c['j_bonf'])]
    return {'ordered FST': None if f is None else int(c['seq'][f]), 'Bonferroni': int(ok.max()) if len(ok) else None}


def main():
    rows = []
    for name, f in CASES.items():
        c = load(f); n_res, n_ev = len(c['Y']), len(c['p_ev'])
        rr = {'reservoir': np.random.default_rng(2), 'fresh': np.random.default_rng(3)}
        sel = {(s, m, a): [] for s in rr for m in ('ordered FST', 'Bonferroni') for a in ALPHAS}
        gap = []                                                      # empirical minus true E lbar, per set, at every lambda
        for _ in range(N_REPS):
            i = rr['reservoir'].choice(n_res, N_CAL, replace=False)
            Rres = lbar_mean(c['D_res'][i], c['Y'][i])
            i = rr['fresh'].integers(0, n_ev, N_CAL)
            Rfr = lbar_mean(c['D_ev'][i], (rr['fresh'].random(N_CAL) < c['p_ev'][i]).astype(float))
            gap.append(Rres - c['E_lbar'])
            for s, R in (('reservoir', Rres), ('fresh', Rfr)):
                for a in ALPHAS:
                    for m, j in select(c, R, a).items():
                        sel[(s, m, a)].append(j)
        whole = lbar_mean(c['D_res'], c['Y']) - c['E_lbar']           # bias of the whole reservoir
        for (s, m, a), js in sel.items():
            out = [j is not None and c['E_lbar'][j] > a for j in js]
            rows.append(dict(case=name, scheme=s, method=m, alpha=a, floor=c['C'] + c['R_true'].min(),
                             empty=np.mean([j is None for j in js]), outage=np.mean(out),
                             mc_se=np.sqrt(np.mean(out) * (1 - np.mean(out)) / N_REPS),
                             size=np.mean([0 if j is None else c['D_ev'][:, j].mean() for j in js]),
                             R=np.nanmean([np.nan if j is None else c['R_true'][j] for j in js]),
                             reservoir_bias_at_lam=np.nanmean([np.nan if j is None else whole[j] for j in js])))
        print(f'{name}: reservoir minus true E lbar, over lambda: min {whole.min():+.4f}, max {whole.max():+.4f}', flush=True)
    df = pd.DataFrame(rows); out = os.path.join(DATA, 'ltt_fresh_check'); os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, 'fresh_vs_reservoir.csv'), index=False)
    wide = df.pivot_table(index=['case', 'method', 'alpha'], columns='scheme', values=['outage', 'empty', 'size'], sort=False)
    print(wide.round(3).to_string())
    print('\nbias of the reservoir at the selected lambda (ordered FST):')
    print(df[(df.scheme == 'reservoir') & (df.method == 'ordered FST')][['case', 'alpha', 'reservoir_bias_at_lam']]
          .round(4).to_string(index=False))


if __name__ == '__main__':
    main()
