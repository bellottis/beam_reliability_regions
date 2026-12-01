# -*- coding: utf-8 -*-
"""
Reliability set estimation on the synthetic dataset, against the TRUE region.

Input: a folder with pool.npz, eval_px.npz, eval_grid.npz (make_sionna_dataset.py,
or make_mock_dataset.py for testing).

    1. pool (i.i.d. points) -> beam-train | beam-val | calibration reservoir.
    2. NN beam predictor (as in the paper) on beam-train, epoch chosen on beam-val;
       k = --k (default 5; several k in one run, one subfolder each).
    3. Y = 1{best beam in top-k0(x)},  pi(x) = top-k0 softmax mass,
       X_hat(lambda) = {x : pi(x) >= 1 - lambda}.
    4. Truth: p(x) = P(Y = 1 | x) = mean over the R draws of eval_* of
       1{best_r in top-k0(x)};  X_R = {x : p(x) >= p_R}.
    5. n_reps times: draw n_cal calibration points from the reservoir and choose lambda
         LTT-Bonf   empirical surrogate loss lbar = p_R d (1-Y) + (1-p_R)(1-d) Y in [0, p_R],
                    H_j: E lbar(lambda_j) > alpha on a grid of K = 10 values in [0.04, 0.40],
                    HB p-values (B = p_R), reject at delta / K; largest certified lambda
         LTT-FST    false inclusion  l_FI = p_R d (1-Y) in {0, p_R} (non-decreasing in lambda),
                    H_j: E l_FI(lambda_j) > alpha, fixed sequence from lambda = 0 upward
                    at level delta, HB p-values (B = p_R)
         Naive      the same empirical risk, no test: largest lambda with R_hat <= alpha
                    (on the Bonferroni grid for lbar, on the full grid for l_FI)
       alphas as in ltt_k3_emp_thinning.ipynb (lbar) and ltt_k5_fi_thinning.ipynb (l_FI)
       and evaluate the set on eval_px (x ~ P_X) against the true X_R:
       S-diff, Type I, Type II (relset.metrics.evaluate), true E lbar, true E fi,
       P(true risk > alpha) over the reps (should be <= delta for LTT).

    python reliability/synthetic/run_reliability.py <data_folder> [--k 3 | --k 1,2,3,5]
"""
import json
import os
import sys
import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from scipy.special import xlogy
from scipy.stats import binom

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(here))
from original_repo import ORIGINAL_REPO as repo_root   # noqa: E402  (train_test_func.py)
sys.path.insert(0, repo_root)
os.chdir(repo_root)                      # train_net copies train_test_func.py from the cwd
import beam_predictors as bp             # noqa: E402

relset_repo = os.path.join(os.path.expanduser('~'), 'OneDrive - Northeastern University',
                           'PAPERS', 'repo')
sys.path.insert(0, relset_repo)
from relset.metrics import evaluate as true_metrics   # noqa: E402

import argparse                          # noqa: E402
ap = argparse.ArgumentParser()
ap.add_argument('data_folder')
ap.add_argument('--k', default='5', help="top-k of Y; a list '1,2,3,5' runs every k "
                "(NN trained once, same calibration sets); 'k0' = ceil(b90) on beam-val")
args = ap.parse_args()
data_folder = args.data_folder
save_folder = os.path.join(os.path.expanduser('~'), 'OneDrive - Northeastern University',
                           'Desktop', 'pbp_results', f'synth_reliability_{time.time():.0f}')

# ------------------------------------------------------------------ settings
seed = 0
split = [0.3, 0.1, 0.6]          # beam-train, beam-val, calibration reservoir (of the pool)
n_cal = 2000                     # calibration points per repetition
n_reps = 500
b_conf = 0.9                     # for --k k0
p_R = 0.9
delta = 0.1
lams = np.round(np.arange(0, 1 + 1e-9, 0.0025), 4)
grid_bonf = np.round(np.linspace(0.04, 0.40, 10), 4)        # Bonferroni grid (K = 10)
alphas_lbar = [0.10, 0.12, 0.14, 0.16, 0.20]                # Bonf, empirical surrogate loss
alphas_fi = [0.01, 0.02, 0.03, 0.05, 0.08]                  # FST, l_FI = p_R d (1-Y)
COLORS = {'Naive-emp': '#eb6834', 'LTT-Bonf': '#a43fbf', 'Naive-FI': '#eda100',
          'LTT-FST': '#2a78d6'}

os.makedirs(save_folder, exist_ok=True)
rng = np.random.default_rng(seed)


def load(name):
    return dict(np.load(os.path.join(data_folder, f'{name}.npz')))


pool, ev, grid = load('pool'), load('eval_px'), load('eval_grid')
xmin, xmax, ymin, ymax = pool['region']
lo, span = np.array([xmin, ymin]), np.array([xmax - xmin, ymax - ymin])
norm = lambda x: (x - lo) / span                                     # min-max, as in the paper
n_beams = pool['pow_db'].shape[1]

# ------------------------------------------------------------------ 1-2. beam predictor
n = len(pool['x'])
perm = rng.permutation(n)
cuts = (np.cumsum(split)[:-1] / np.sum(split) * n).astype(int)
tr, va, res = np.split(perm, cuts)
x_all, y_all = norm(pool['x']), pool['best'].astype(int)
pred = bp.train_predictor('NN', x_all[tr], y_all[tr], x_all[va], y_all[va],
                          os.path.join(save_folder, 'NN'), n_beams=n_beams, seed=seed)

def analyse(k0, out_dir):
    """Everything for one k: labels, truth, calibration, report, plots."""
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed + 1)          # same calibration sets for every k
    def topk_and_pi(x):
        pr = pred.softmax(norm(x))
        top = np.argsort(-pr, axis=1)[:, :k0]
        return top, np.take_along_axis(pr, top, axis=1).sum(1)


    def true_p(d):
        top, pi = topk_and_pi(d['x'])
        hit = (d['best'][:, :, None].astype(int) == top[:, None, :]).any(-1)    # (n, R)
        return hit.mean(1), pi


    top_res, pi_res = topk_and_pi(pool['x'][res])
    Y = (top_res == y_all[res][:, None]).any(1).astype(int)
    p_ev, pi_ev = true_p(ev)
    p_gr, pi_gr = true_p(grid)
    R_ev = ev['best'].shape[1]

    # ------------------------------------------------------------------ losses on the lambda grid
    D_res = (1 - pi_res)[:, None] <= lams[None]                  # x in X_hat(lambda)
    LBAR = p_R * D_res * (1 - Y)[:, None] + (1 - p_R) * ~D_res * Y[:, None]
    FI = p_R * (D_res & (Y == 0)[:, None])                       # l_FI in {0, p_R}
    D_ev = (1 - pi_ev)[:, None] <= lams[None]
    E_lbar = (p_R * D_ev * (1 - p_ev)[:, None] + (1 - p_R) * ~D_ev * p_ev[:, None]).mean(0)
    E_fi = p_R * (D_ev * (1 - p_ev)[:, None]).mean(0)
    in_true = p_ev >= p_R
    bayes_lbar = np.mean(np.where(in_true, p_R * (1 - p_ev), (1 - p_R) * p_ev))
    j_bonf = np.array([int(np.argmin(np.abs(lams - l))) for l in grid_bonf])


    def hb_pvalues(R, n, alpha, B):
        """Hoeffding-Bentkus p-values of H: E[Z] > alpha, Z i.i.d. in [0, B], mean R (vector)."""
        L, a = np.asarray(R) / B, alpha / B
        if a >= 1:
            return np.zeros_like(L)
        h1 = xlogy(L, L / a) + xlogy(1 - L, (1 - L) / (1 - a))
        p_h = np.where(L < a, np.exp(-n * h1), 1.0)
        p_b = np.e * binom.cdf(np.ceil(n * L - 1e-9), n, a)
        return np.minimum(1.0, np.minimum(p_h, p_b))


    def fst(pvals):
        """Largest index certified by fixed-sequence testing from index 0 (None: nothing)."""
        ok = pvals <= delta
        f = len(ok) if ok.all() else int(np.argmin(ok))
        return f - 1 if f > 0 else None


    def select(cal):
        m = len(cal)
        Rl, Rf = LBAR[cal].mean(0), FI[cal].mean(0)
        largest = lambda js: int(np.max(js)) if len(js) else None
        out = {}
        for a in alphas_lbar:
            out[f'Naive-emp a={a}'] = largest(j_bonf[Rl[j_bonf] <= a])
            out[f'LTT-Bonf a={a}'] = largest(j_bonf[hb_pvalues(Rl[j_bonf], m, a, p_R)
                                                    <= delta / len(j_bonf)])
        for a in alphas_fi:
            out[f'Naive-FI a={a}'] = largest(np.flatnonzero(Rf <= a))
            out[f'LTT-FST a={a}'] = fst(hb_pvalues(Rf, m, a, p_R))
        return out


    def assess(j, method):
        inc = np.zeros(len(p_ev), bool) if j is None else D_ev[:, j]
        r = true_metrics(inc, p_ev, p_R)
        el = np.mean((1 - p_R) * p_ev) if j is None else E_lbar[j]
        ef = 0.0 if j is None else E_fi[j]
        a = float(method.split('a=')[1]) if 'a=' in method else np.nan
        risk = el if method.startswith(('LTT-Bonf', 'Naive-emp')) else ef
        # violation (outage): only for a selected lambda (nothing selected: the empty set is
        # used, whose E lbar = (1-p_R) P(Y=1) may exceed alpha, but no claim was made)
        return {'lambda': np.nan if j is None else lams[j], 'empty': float(j is None),
                'size': inc.mean(), **r, 'E_lbar': el, 'E_fi': ef,
                'violation': float(j is not None and risk > a) if a == a else np.nan,
                'overhead_saved': inc.mean() * (1 - k0 / n_beams)}


    methods = list(select(np.arange(10)).keys())
    results = {m: [] for m in methods}
    for rep in range(n_reps):
        cal = rng.choice(len(res), size=n_cal, replace=False)
        for m, j in select(cal).items():
            results[m].append(assess(j, m))
    agg = lambda k, x: np.nanmedian(x) if k == 'lambda' else np.nanmean(x)
    summary = {m: {k: float(agg(k, [r[k] for r in v])) if not np.all(np.isnan([r[k] for r in v]))
                   else np.nan for k in v[0]} for m, v in results.items()}
    oracle = {'true X_R': {**true_metrics(in_true, p_ev, p_R), 'size': in_true.mean(),
                           'E_lbar': bayes_lbar, 'E_fi': float(p_R * np.mean(in_true * (1 - p_ev)))}}

    # ------------------------------------------------------------------ report
    acc1 = np.mean(pred.rank(x_all[res])[:, 0] == y_all[res])
    keys = ['lambda', 'empty', 'size', 'sdiff', 'type1', 'type2', 'E_lbar', 'E_fi', 'violation',
            'overhead_saved']
    lines = [f'data: {data_folder}',
             f'pool {n} = beam-train {len(tr)} / beam-val {len(va)} / reservoir {len(res)}; '
             f'n_cal = {n_cal}, {n_reps} reps; eval_px {len(p_ev)} points x {R_ev} draws',
             f'k = {k0} (Y = 1{{best beam in top-{k0}}}); top-1 acc (reservoir) = {acc1:.3f}; '
             f'P(Y=1) = {Y.mean():.3f}; p_R = {p_R}, delta = {delta}',
             f'P_X(X_R) = {in_true.mean():.3f}; min_lambda E lbar = {E_lbar.min():.4f} at lambda = '
             f'{lams[np.argmin(E_lbar)]}; Bayes E lbar (true X_R) = {bayes_lbar:.4f}',
             f'alphas: LTT-Bonf (E lbar) {alphas_lbar}; LTT-FST (E fi) {alphas_fi}',
             f'MC error of p(x) near p_R: +- {np.sqrt(p_R * (1 - p_R) / R_ev):.3f}', '',
             f'{"method":<20}' + ''.join(f'{k:>15}' for k in keys)]
    for m in methods:
        lines.append(f'{m:<20}' + ''.join(f'{summary[m][k]:15.4f}' for k in keys))
    o = oracle['true X_R']
    lines.append(f'{"true X_R":<20}{"":>30}' + ''.join(
        f'{o[k]:15.4f}' for k in ['size', 'sdiff', 'type1', 'type2', 'E_lbar', 'E_fi']))
    lines += ['', 'lambda: median over the reps that certify something; empty: share of reps '
              'with nothing certified (empty set used). size = P_X(X_hat). violation = '
              f'P(certified and true risk > alpha) over the reps (LTT guarantee: <= delta = '
              f'{delta}); risk = E lbar for Bonf, E fi for FST. Other columns: all reps.']
    print('\n'.join(lines))
    with open(os.path.join(out_dir, 'summary.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    np.savez(os.path.join(out_dir, 'results.npz'), lams=lams, E_lbar=E_lbar, E_fi=E_fi,
             p_ev=p_ev, pi_ev=pi_ev, p_grid=p_gr, pi_grid=pi_gr, k0=k0,
             **{f'{m}__{k}': [r[k] for r in results[m]] for m in methods for k in keys})

    # ------------------------------------------------------------------ plots
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                         'grid.color': '#e6e5e0', 'grid.linewidth': 0.8})
    mid = lambda al: al[len(al) // 2]
    show = [f'Naive-emp a={mid(alphas_lbar)}', f'LTT-Bonf a={mid(alphas_lbar)}',
            f'Naive-FI a={mid(alphas_fi)}', f'LTT-FST a={mid(alphas_fi)}']
    col = lambda m: COLORS[m.split(' ')[0]]


    def savefig(fig, name):
        fig.savefig(os.path.join(out_dir, name + '.png'), dpi=150, bbox_inches='tight')
        fig.savefig(os.path.join(out_dir, name + '.pdf'), bbox_inches='tight')


    # 1. true risk curves and the chosen lambdas
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for ax, curve, lab, al, fams in [
            (axs[0], E_lbar, r'true $E\,\bar\ell(\lambda)$', alphas_lbar, ['Naive-emp', 'LTT-Bonf']),
            (axs[1], E_fi, r'true $E\,\ell_{FI}(\lambda) = p_R\,P(x\in\hat X(\lambda), Y=0)$',
             alphas_fi, ['Naive-FI', 'LTT-FST'])]:
        ax.plot(lams, curve, color='#0b0b0b', lw=2, label=lab)
        a = mid(al)                                 # main alpha only (readability)
        ax.axhline(a, color='#52514e', lw=0.8, ls=':')
        for fam in fams:
            lam_hat = np.array([r['lambda'] for r in results[f'{fam} a={a}']])
            lam_hat = lam_hat[lam_hat >= 0]
            if len(lam_hat):
                ax.axvspan(*np.percentile(lam_hat, [10, 90]), color=COLORS[fam], alpha=0.15, lw=0)
                ax.axvline(np.median(lam_hat), color=COLORS[fam], lw=1.5,
                           label=rf'{fam} $\alpha$={a}: median, 10-90%')
        ax.set_xlabel(r'$\lambda$')
        ax.set_xlim(0, min(1, 2 * max(0.15, np.percentile(
            [r['lambda'] for m in methods for r in results[m]], 99))))
        ax.legend(frameon=False, fontsize=7)
    axs[0].set_ylim(0, max(2 * E_lbar.min() + 0.05, 1.2 * max(alphas_lbar)))
    axs[1].set_ylim(0, 2 * max(alphas_fi))
    fig.suptitle(f'True risks (on $P_X$) and the $\\lambda$ chosen over {n_reps} calibration sets '
                 f'($n$={n_cal}, $k_0$={k0}, $p_R$={p_R}, $\\delta$={delta})', fontsize=10)
    fig.tight_layout()
    savefig(fig, 'risk_curves')

    # 2. calibration of the working model: pi(x) vs true p(x)
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.scatter(pi_ev, p_ev, s=5, color='#2a78d6', alpha=0.4)
    ax.plot([0, 1], [0, 1], color='#52514e', lw=1, ls=':')
    ax.axhline(p_R, color='#eb6834', lw=1, ls='--')
    ax.axvline(p_R, color='#eb6834', lw=1, ls='--')
    ax.set_xlabel(r'working model $\pi(x)$ (top-$k_0$ softmax mass)')
    ax.set_ylabel(r'true $p(x) = P(Y=1\mid x)$')
    ax.set_title(f'eval points from $P_X$ ({len(p_ev)})', fontsize=10)
    savefig(fig, 'pi_vs_p')

    # 3. maps on the grid: density, pi, p, and the sets vs the true X_R
    shape = tuple(grid['grid_shape'])
    off = np.asarray(grid['density']) <= 0                # buildings: blank in the maps
    G = lambda v: np.where(off, np.nan, np.asarray(v, float)).reshape(shape)
    ext = [xmin, xmax, ymin, ymax]
    in_true_g = p_gr >= p_R
    fin = {m: [r['lambda'] for r in results[m]] for m in show}
    panels = [('density of $P_X$ (and beam-train points)', G(grid['density']), 'Greys', None),
              (r'working model $\pi(x)$', G(pi_gr), 'Blues', (0, 1)),
              (r'true $p(x)$', G(p_gr), 'Blues', (0, 1))]
    cat = ListedColormap(['#f2f1ec', '#1baf7a', '#eda100', '#d0342c'])   # out, both, missed, false in
    for m in show:
        lam_all = np.array(fin[m], float)
        share_empty = np.mean(np.isnan(lam_all))
        if share_empty > 0.5:                       # median rep: nothing certified
            inc, lab = np.zeros_like(in_true_g), f'empty set (nothing certified in ' \
                                                 f'{100 * share_empty:.0f}% of reps)'
        else:
            lam_m = float(np.nanmedian(lam_all))
            inc, lab = (1 - pi_gr) <= lam_m, f'median λ = {lam_m:.3f}'
        code = np.where(inc & in_true_g, 1, np.where(in_true_g, 2, np.where(inc, 3, 0)))
        panels.append((f'{m.replace(" a=", ", α=")}: {lab}', G(code), cat, (0, 3)))
    h = 11 * span[1] / span[0]
    fig, axs = plt.subplots(len(panels), 1, figsize=(11, 0.9 + len(panels) * (h + 0.55)),
                            sharex=True)
    for ax, (title, img, cmap, lim) in zip(axs, panels):
        im = ax.imshow(img, origin='lower', extent=ext, cmap=cmap, aspect='equal',
                       vmin=None if lim is None else lim[0], vmax=None if lim is None else lim[1],
                       interpolation='nearest')
        ax.set_title(title, fontsize=9, loc='left')
        ax.grid(False)
        if cmap is not cat:
            fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
        else:
            ax.contour(*np.meshgrid(np.linspace(xmin, xmax, shape[1]),
                                    np.linspace(ymin, ymax, shape[0])),
                       G(in_true_g), levels=[0.5], colors='#0b0b0b', linewidths=0.6)
    axs[0].scatter(*pool['x'][tr].T, s=1, color='#2a78d6', alpha=0.3)
    axs[-1].set_xlabel('x (m)')
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in cat.colors]
    fig.legend(handles, ['outside both', r'in $\hat X$ and $X_R$', r'in $X_R$ only (missed)',
                         r'in $\hat X$ only (false inclusion)'], loc='lower center', ncol=4,
               frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    savefig(fig, 'maps')
    with open(os.path.join(out_dir, 'settings.json'), 'w') as f:
        json.dump(dict(data_folder=data_folder, split=split, n_cal=n_cal, n_reps=n_reps, k0=k0,
                       p_R=p_R, delta=delta, grid_bonf=grid_bonf.tolist(), alphas_fi=alphas_fi,
                       alphas_lbar=alphas_lbar, seed=seed), f, indent=2)
    print(f'Saved in {out_dir}')


probs_va = pred.softmax(x_all[va])
for k in args.k.split(','):
    if k == 'k0':                          # ceil(b90) on beam-val
        cum = np.cumsum(-np.sort(-probs_va, axis=1), axis=1)
        k = int(np.ceil((np.argmax(cum >= b_conf, axis=1) + 1).mean()))
    analyse(int(k), os.path.join(save_folder, f'k{int(k)}'))
