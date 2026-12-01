"""Run the two LTT notebooks (ltt_sionna_powermap_gauss.ipynb, fixed k = 3; ltt_sionna_adaptive_k_gauss.ipynb, adaptive k) on
several networks and collect their results. The notebooks' code is executed as it is, with CASES replaced (no output written to
the report).

    python run_ltt_seeds.py gauss      sigma 25 m, noise and no noise, 5 trainings  -> DATA/seeds/ltt_gauss/
    python run_ltt_seeds.py s40        sigma 40 vs 25 m, noise, 5 trainings, local risk -> DATA/seeds/ltt_s40_vs_s25/
    python run_ltt_seeds.py s40_both   sigma 40 and 25 m, noise and no noise, first training -> DATA/ltt_s40_both/
    python run_ltt_seeds.py sweep      sigma 15, 25, 40, 60 m and uniform, noise, 5 trainings -> DATA/seeds/sigma_sweep/

Report: 5-training ranges (Results of the calibration), tab:local_risk, tab:powermap_ltt_s40, tab:powermap_adaptive_s40,
panels of fig:sigma_sweep (with fig_sigma_sweep.py).
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import DATA, P_R, ALPHA, TOL, SEEDS, folder, run_notebook

FIXED, ADAPT, STOP = 'ltt_sionna_powermap_gauss.ipynb', 'ltt_sionna_adaptive_k_gauss.ipynb', 'main_tab.to_csv'


def long_table(mt, index_name):
    out = []
    for case in mt.columns.get_level_values(1).unique():
        sub = mt.xs(case, axis=1, level=1).copy(); sub.insert(0, 'case', case); out.append(sub)
    df = pd.concat(out); df.index.name = index_name
    return df.reset_index()


def fixed_and_adaptive(cases, fig, rename_main=None):
    rep = () if rename_main is None else ((f"D['noise 15 dB']", f"D[{rename_main!r}]"),)
    gf = run_notebook(FIXED, cases, STOP, fig, rep)
    ga = run_notebook(ADAPT, cases, STOP, fig, rep)
    return gf, ga, long_table(gf['main_tab'], 'method'), long_table(ga['main_tab'], 'rule')


def local_risk(gf, bands=((0, 25), (25, 50), (50, 75), (75, 200))):
    """Region of LTT-FST on l_FI in every calibration set, evaluated in bands of distance from the BS."""
    rows = []
    for name, c in gf['D'].items():
        ev = np.load(os.path.join(DATA, gf['CASES'][name], 'eval.npz'))
        dist = np.hypot(*(ev['x'] - c['bs'][:2]).T)
        masks = [(f'{a}-{b} m', (dist >= a) & (dist < b)) for a, b in bands] + [('all', np.ones(len(dist), bool))]
        rr = np.random.default_rng(gf['seed'] + 2); acc = {lab: [] for lab, _ in masks}
        for _ in range(gf['n_reps']):
            cal = rr.choice(len(c['Y']), gf['n_cal'], replace=False)
            j = gf['select'](c, cal, gf['alpha_fi'], gf['alpha_lbar'])[('LTT-FST', 'l_FI')]
            inc = np.zeros(len(c['p_ev']), bool) if j is None else c['D_ev'][:, j]
            for lab, m in masks:
                lr = P_R * np.mean(inc[m] * (1 - c['p_ev'][m]))
                acc[lab].append((np.mean(1 - c['p_ev'][m & inc]) if (m & inc).any() else np.nan, lr, lr > gf['alpha_fi']))
        for lab, v in acc.items():
            v = np.array(v, float)
            rows.append({'case': name, 'band': lab, 'fail rate inside': np.nanmean(v[:, 0]), 'local risk': v[:, 1].mean(),
                         'local risk > alpha': v[:, 2].mean()})
    return pd.DataFrame(rows)


def save(dfs, out):
    os.makedirs(out, exist_ok=True)
    for nm, df in dfs.items():
        df.to_csv(os.path.join(out, f'{nm}_all_seeds.csv'), index=False)
        keys = [c for c in ('method', 'rule', 'case', 'band') if c in df.columns]
        num = df.drop(columns=['seed']).groupby(keys, sort=False).agg(['mean', 'std'])
        num.to_csv(os.path.join(out, f'{nm}_mean_std.csv'))
    print('saved in', out)


def mode_gauss():
    out = os.path.join(DATA, 'seeds', 'ltt_gauss'); fx, ad, ex = [], [], []
    for s in SEEDS:
        cases = {'noise 15 dB': folder(25, s, True), 'no noise': folder(25, s, False)}
        gf, ga, f, a = fixed_and_adaptive(cases, os.path.join(out, 'tmp'))
        fx.append(f.assign(seed=s)); ad.append(a.assign(seed=s))
        r06 = gf['run'](gf['alpha_fi'], 0.06); a05 = ga['run'](0.05)
        for name, c in gf['D'].items():
            e06 = lambda meth: r06[(r06.case == name) & (r06.method == meth) & (r06.loss == 'lbar')]['empty'].mean()
            ex.append({'seed': s, 'case': name, 'C': c['C'], 'R*': c['R_true'].min(), 'floor': c['floor'],
                       'best IoU': c['iou_curve'].max(), 'Spearman eval': spearmanr(c['pi_ev'], c['p_ev'])[0],
                       'fail top-3 whole area': 1 - c['p_ev'].mean(), 'E l_FI full region': P_R * (1 - c['p_ev'].mean()),
                       'empty Bonferroni at lbar 0.06': e06('Bonferroni'), 'empty ordered FST at lbar 0.06': e06('ordered FST'),
                       'adaptive LTT beams at 0.05': a05[(a05.case == name) & (a05.method == 'LTT-FST, adaptive')].beams.mean(),
                       'ideal full sweep share': ga['D'][name]['ideal']['full']})
        print(f'gauss: seed {s} done', flush=True)
    save({'fixed_k3': pd.concat(fx), 'adaptive': pd.concat(ad)}, out)
    pd.DataFrame(ex).to_csv(os.path.join(out, 'extra_all_seeds.csv'), index=False)


def mode_s40():
    out = os.path.join(DATA, 'seeds', 'ltt_s40_vs_s25'); fx, ad, lr = [], [], []
    for s in SEEDS:
        cases = {'sigma 40': folder(40, s), 'Gaussian at the BS': folder(25, s)}
        gf, ga, f, a = fixed_and_adaptive(cases, os.path.join(out, 'tmp'), rename_main='Gaussian at the BS')
        fx.append(f.assign(seed=s)); ad.append(a.assign(seed=s)); lr.append(local_risk(gf).assign(seed=s))
        print(f's40: seed {s} done', flush=True)
    save({'fixed_k3': pd.concat(fx), 'adaptive': pd.concat(ad), 'local_risk': pd.concat(lr)}, out)


def mode_s40_both():
    out = os.path.join(DATA, 'ltt_s40_both'); os.makedirs(out, exist_ok=True)
    for sg in (40, 25):
        cases = {'noise 15 dB': folder(sg, 0, True), 'no noise': folder(sg, 0, False)}
        gf, ga, f, a = fixed_and_adaptive(cases, out)
        f.to_csv(os.path.join(out, f'fixed_k3_s{sg}.csv'), index=False); a.to_csv(os.path.join(out, f'adaptive_s{sg}.csv'), index=False)
        print(f'\n#### sigma {sg}: fixed k = 3'); print(gf['main_tab'][['outage', 'empty', 'size', 'false in', 'IoU']].to_string())
        for name, c in gf['D'].items():
            plug = c['pi_ev'] >= P_R
            print(f"  {name}: floor {c['floor']:.4f}, best IoU {c['iou_curve'].max():.2f}, "
                  f"plug-in false share {np.mean(c['p_ev'][plug] < P_R - TOL):.2f}")
        print(f'#### sigma {sg}: adaptive'); print(ga['main_tab'].to_string())


def mode_sweep():
    out = os.path.join(DATA, 'seeds', 'sigma_sweep'); rows = []
    for sg in (15, 25, 40, 60, np.inf):
        for s in SEEDS:
            f = folder(sg, s)
            ev = np.load(os.path.join(DATA, f, 'eval.npz')); tr = np.load(os.path.join(DATA, f, 'truth.npz'))
            p, pi = ev['pk'][:, 2].astype(float), ev['pik'][:, 2].astype(float)
            dist = np.hypot(*(ev['x'] - tr['bs'][:2]).T); xr, plug = p >= P_R - TOL, pi >= P_R
            r = {'sigma': sg, 'seed': s, 'mean p3': p.mean(), 'mean p3 near BS': p[dist < 25].mean(),
                 'mean p3 other': p[dist >= 25].mean(), 'X_R': xr.mean(), 'Spearman cells': spearmanr(pi, p)[0],
                 'plug-in false share': np.mean(~xr[plug])}
            gf, ga, _, _ = fixed_and_adaptive({'noise 15 dB': f}, os.path.join(out, 'tmp'))
            c = gf['D']['noise 15 dB']; res = gf['res']
            r['best IoU'], r['floor lbar'] = c['iou_curve'].max(), c['floor']
            for meth, loss in (('LTT-FST', 'l_FI'), ('ordered FST', 'lbar'), ('Naive', 'l_FI')):
                d = res[(res.method == meth) & (res.loss == loss)]
                for m in ('outage', 'size', 'IoU', 'false in', 'empty'):
                    r[f'{meth} {m}'] = d[m].mean()
            r['plug-in size'] = c['D_ev'][:, c['j_plug']].mean()
            r['plug-in false in'] = np.mean(c['D_ev'][:, c['j_plug']] & ~c['in_true'])
            rr = np.random.default_rng(gf['seed'] + 2); loc = {k: [] for k in ('far', 'near', 'far_fail', 'near_fail')}
            for _ in range(gf['n_reps']):
                cal = rr.choice(len(c['Y']), gf['n_cal'], replace=False)
                j = gf['select'](c, cal, gf['alpha_fi'], gf['alpha_lbar'])[('LTT-FST', 'l_FI')]
                inc = np.zeros(len(c['p_ev']), bool) if j is None else c['D_ev'][:, j]
                for key, m in (('far', dist >= 75), ('near', dist < 25)):
                    loc[key].append(P_R * np.mean(inc[m] * (1 - c['p_ev'][m])) > gf['alpha_fi'])
                    loc[key + '_fail'].append(np.mean(1 - c['p_ev'][m][inc[m]]) if inc[m].any() else np.nan)
            r['local risk > alpha, beyond 75 m'], r['local risk > alpha, within 25 m'] = np.mean(loc['far']), np.mean(loc['near'])
            r['fail rate in region, beyond 75 m'] = np.nanmean(loc['far_fail']) if np.isfinite(loc['far_fail']).any() else np.nan
            r['fail rate in region, within 25 m'] = np.nanmean(loc['near_fail']) if np.isfinite(loc['near_fail']).any() else np.nan
            mt = ga['main_tab']; get = lambda rule, col: float(mt.loc[rule, (col, 'noise 15 dB')])
            r['adaptive: ideal beams'] = get('ideal k* (truth)', 'beams')
            r['adaptive: plug-in risk'] = get('plug-in (lambda = 1 - p_R)', 'risk')
            r['adaptive: LTT beams'] = get('LTT-FST, adaptive', 'beams')
            r['adaptive: LTT outage'] = get('LTT-FST, adaptive', 'outage')
            r['fixed k=5: LTT beams'] = get('LTT-FST, fixed k = 5', 'beams')
            rows.append(r); print(f'sweep: sigma {sg}, seed {s} done', flush=True)
    df = pd.DataFrame(rows); os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, 'sigma_sweep_all_eval.csv'), index=False)
    df.drop(columns='seed').groupby('sigma').agg(['mean', 'std']).to_csv(os.path.join(out, 'sigma_sweep_mean_std.csv'))
    print('saved in', out)


if __name__ == '__main__':
    {'gauss': mode_gauss, 's40': mode_s40, 's40_both': mode_s40_both, 'sweep': mode_sweep}[sys.argv[1]]()
