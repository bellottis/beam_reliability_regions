"""Figures of the power-map subsection that are not made by a notebook.

    python figures.py conf_vs_dist   report/figures/powermap_conf_vs_dist.png    (fig:conf_vs_dist)
    python figures.py sigma_sweep    report/figures/powermap_sigma_sweep.png     (fig:sigma_sweep; needs run_ltt_seeds.py sweep)
    python figures.py p3_hist        DATA/figures_overview_gauss/5_p3_hist.png  (histogram of p^3 over the users, draft)
    python figures.py all
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import DATA, P_R, REPORT_FIG, folder


def conf_vs_dist(out=os.path.join(REPORT_FIG, 'powermap_conf_vs_dist.png')):
    """Top-3 accuracy p^3 and confidence pi^3 against the distance from the BS, mean over the evaluation points in 15 m bands."""
    e = np.array([0, 15, 30, 45, 60, 75, 90, 112]); mid = (e[:-1] + e[1:]) / 2
    fig, axs = plt.subplots(2, 2, figsize=(10, 6.6), sharex=True, sharey=True)
    for r, (noise, rowname) in enumerate(((True, 'noise at 15 dB'), (False, 'no noise'))):
        for c, sig in enumerate((40, 25)):
            ax, f = axs[r, c], folder(sig, 0, noise)
            t, ev = np.load(os.path.join(DATA, f, 'truth.npz')), np.load(os.path.join(DATA, f, 'eval.npz'))
            b = np.digitize(np.hypot(*(ev['x'] - t['bs'][:2]).T), e[1:-1])
            p = np.array([ev['pk'][b == i, 2].mean() for i in range(len(mid))])
            pi = np.array([ev['pik'][b == i, 2].mean() for i in range(len(mid))])
            ax.fill_between(mid, p, pi, where=pi >= p, interpolate=True, color='#d62728', alpha=.18, lw=0, label=r'$\pi^3 > p^3$ (over-confident)')
            ax.fill_between(mid, p, pi, where=pi < p, interpolate=True, color='#1f77b4', alpha=.18, lw=0, label=r'$\pi^3 < p^3$ (under-confident)')
            ax.plot(mid, p, '-o', color='k', ms=4, label=r'$p^3$: true top-3 accuracy')
            ax.plot(mid, pi, '--s', color='#7f7f7f', ms=4, label=r'$\pi^3$: confidence of the network')
            ax.axvline(sig, color='k', ls=':', lw=1); ax.text(sig + 1.5, 0.03, rf'$\sigma = {sig}$ m', fontsize=9)
            ax.set_title(rf'$\sigma = {sig}$ m, {rowname}', fontsize=11); ax.set_xlim(0, 112); ax.set_ylim(0, 1.02); ax.grid(alpha=.3)
            if r == 1: ax.set_xlabel('distance from the BS (m)')
            if c == 0: ax.set_ylabel('mean over the users')
    h, l = axs[0, 1].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=4, fontsize=9, frameon=False)
    plt.tight_layout(rect=(0, 0.045, 1, 1)); fig.savefig(out, dpi=200); print('saved', out)


def sigma_sweep(src=os.path.join(DATA, 'seeds', 'sigma_sweep', 'sigma_sweep_all_eval.csv'),
                out=os.path.join(REPORT_FIG, 'powermap_sigma_sweep.png')):
    agg = pd.read_csv(src).drop(columns='seed').groupby('sigma').agg(['mean', 'std'])
    lab = [f'{int(v)}' if np.isfinite(v) else 'unif.' for v in agg.index.values]; xs = np.arange(len(lab))
    plt.rcParams.update({'font.size': 10})
    panels = [
        ('(a) the network', '', [('mean p3 near BS', 'mean $p^3$, within $25$ m of the BS'), ('mean p3 other', 'mean $p^3$, elsewhere'),
                                 ('X_R', r'$P_X(\mathcal{X}_R^3)$')]),
        ('(b) the score $\\pi^3$', '', [('Spearman cells', 'Spearman corr. of $\\pi^3$ and $p^3$'),
                                         ('plug-in false share', 'false share of the plug-in region'), ('best IoU', 'best IoU of any threshold')]),
        ('(c) LTT-FST on $\\ell_{FI}$, $\\alpha = 0.03$', '', [('LTT-FST size', 'size of the region'), ('LTT-FST IoU', 'IoU with $\\mathcal{X}_R^3$'),
                                                               ('LTT-FST outage', 'outage')]),
        ('(d) failure rate inside the LTT region', '', [('fail rate in region, within 25 m', 'within $25$ m of the BS'),
                                                        ('fail rate in region, beyond 75 m', 'beyond $75$ m')]),
        ('(e) adaptive number of beams', 'beams per user', [('adaptive: ideal beams', 'ideal $k^\\star$'), ('adaptive: LTT beams', 'LTT-FST, adaptive'),
                                                            ('fixed k=5: LTT beams', 'LTT-FST, fixed $k = 5$')]),
    ]
    fig, axs = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    for ax, (title, yl, cols) in zip(axs.flat, panels):
        for col, name in cols:
            ax.errorbar(xs, agg[(col, 'mean')], yerr=agg[(col, 'std')], marker='o', capsize=3, label=name)
        ax.axvspan(0.5, 1.5, color='0.92', zorder=0)
        ax.set_xticks(xs); ax.set_xticklabels(lab); ax.set_xlabel(r'$\sigma$ of the training density (m)')
        ax.set_title(title); ax.set_ylabel(yl); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    axs[1, 2].axis('off')
    axs[1, 2].text(0.02, 0.55, 'Noise at $15$ dB, $k = 3$, $5$ trainings per $\\sigma$\n(mean $\\pm$ standard deviation).\n'
                   'unif.: uniform training density.\nGrey band: $\\sigma = 25$ m, used in the results.', fontsize=11, va='center')
    fig.savefig(out, dpi=200); print('saved', out)


def p3_hist(out=os.path.join(DATA, 'figures_overview_gauss', '5_p3_hist.png')):
    names = {False: 'cars only (no noise)', True: 'cars + noise (15 dB)'}
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.8), sharey=True, constrained_layout=True)
    for a, (noise, col) in zip(ax, ((False, 'C0'), (True, 'C1'))):
        p = np.load(os.path.join(DATA, folder(25, 0, noise), 'eval.npz'))['pk'][:, 2].astype(float)
        a.hist(p, bins=np.linspace(0, 1, 21), weights=np.ones_like(p) / len(p), color=col, edgecolor='w')
        a.axvline(P_R, color='k', ls='--'); a.set_title(names[noise]); a.set_xlabel('$p^3(x)$')
        a.text(0.30, 0.95, f'mean {p.mean():.2f}\n$0.05 < p^3 < 0.95$: {np.mean((p > .05) & (p < .95)):.0%}\n'
               f'$p^3 = 0$: {np.mean(p <= 1e-9):.0%},  $p^3 = 1$: {np.mean(p >= 1 - 1e-6):.0%}\n'
               f'$X_R^3$ ($p^3 \\geq 0.9$): {np.mean(p >= P_R - 1e-6):.0%}', transform=a.transAxes, va='top', bbox=dict(fc='w', ec='0.7'))
    ax[0].set_ylabel('share of the users'); fig.savefig(out, dpi=150); print('saved', out)


def train_density(out=os.path.join(REPORT_FIG, 'powermap_train_density.png')):
    """Two rows, sigma = 40 m (top) and 25 m (bottom), noise at 15 dB: training positions, p^3 at the cell centres with X_R^3 (red
    dots; share of P_X from the evaluation points), and on the right the ceiling (top) and the change of p^3 from 40 to 25 m."""
    from matplotlib.gridspec import GridSpec
    runs = {sg: folder(sg, 0, True) for sg in (40, 25)}
    T = {sg: np.load(os.path.join(DATA, f, 'truth.npz')) for sg, f in runs.items()}
    X = {sg: np.load(os.path.join(DATA, f, 'train.npz'))['x_tr'] for sg, f in runs.items()}
    XR_share = {sg: np.mean(np.load(os.path.join(DATA, f, 'eval.npz'))['pk'][:, 2] >= P_R - 1e-6) for sg, f in runs.items()}
    cells, bs, cell = T[25]['cells'], T[25]['bs'][:2], float(T[25]['cell'])
    ext = (cells[:, 0].min() - cell / 2, cells[:, 0].max() + cell / 2, cells[:, 1].min() - cell / 2, cells[:, 1].max() + cell / 2)
    ceiling = np.cumsum(-np.sort(-T[25]['q'].astype(float), 1), 1)[:, 2]
    fig = plt.figure(figsize=(18, 7.6))
    gs = GridSpec(2, 6, figure=fig, width_ratios=[1, 1, 0.05, 0.12, 1, 0.05], wspace=0.06, hspace=0.12)

    def frame(ax, sg):
        ax.add_patch(plt.Circle(bs, sg, fill=False, ec='orange', lw=1.5, ls='--'))
        ax.plot(*bs, 'w^', ms=9, mec='k'); ax.set_aspect('equal'); ax.set_xlim(ext[:2]); ax.set_ylim(ext[2:])
        ax.set_xticks([]); ax.set_yticks([])

    for r, sg in enumerate((40, 25)):
        a = fig.add_subplot(gs[r, 0]); a.scatter(*X[sg].T, s=1.5, c='k', alpha=0.45); frame(a, sg)
        a.set_title(rf'Gaussian, $\sigma = {sg}$ m: the {len(X[sg]):,} training positions')
        a = fig.add_subplot(gs[r, 1]); p3 = T[sg]['pk'][:, 2].astype(float)
        im = a.scatter(*cells.T, c=p3, cmap='viridis', vmin=0, vmax=1, s=5, marker='s')
        xr = p3 >= P_R - 1e-6; a.scatter(*cells[xr].T, s=1.2, c='red'); frame(a, sg)
        a.set_title(rf'Gaussian, $\sigma = {sg}$ m: $p^3$; red: $X_R^3$ ({XR_share[sg]:.0%} of $P_X$)')
    cb = fig.colorbar(im, cax=fig.add_subplot(gs[:, 2])); cb.set_label('$p^3$')
    a = fig.add_subplot(gs[0, 4]); im = a.scatter(*cells.T, c=ceiling, cmap='viridis', vmin=0, vmax=1, s=5, marker='s'); frame(a, 40)
    a.set_title('ceiling: best possible top-3 success'); fig.colorbar(im, cax=fig.add_subplot(gs[0, 5])).set_label('best top-3')
    a = fig.add_subplot(gs[1, 4]); dp = T[25]['pk'][:, 2].astype(float) - T[40]['pk'][:, 2].astype(float)
    im = a.scatter(*cells.T, c=dp, cmap='RdBu', vmin=-0.6, vmax=0.6, s=5, marker='s'); frame(a, 25)
    a.set_title(r'change of $p^3$: $\sigma = 25$ m $-$ $\sigma = 40$ m')
    fig.colorbar(im, cax=fig.add_subplot(gs[1, 5])).set_label('change of $p^3$')
    fig.savefig(out, dpi=200, bbox_inches='tight'); print('saved', out)


def ltt_regions(sigma=25, out=None):
    """k = 3: true reliability set X_R^3 and the regions of plug-in, LTT-FST on l_FI and the ordered FST on lbar (median lambda
    over the 500 calibration sets, from run_ltt_seeds.py gauss / s40_both), at the cell centres; size and IoU on the evaluation
    points, as in tab:powermap_ltt. Rows: noise at 15 dB, no noise."""
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    out = out or os.path.join(REPORT_FIG, f'powermap_ltt_regions_s{sigma}.png')
    src = (os.path.join(DATA, 'seeds', 'ltt_gauss', 'fixed_k3_all_seeds.csv') if sigma == 25
           else os.path.join(DATA, 'ltt_s40_both', f'fixed_k3_s{sigma}.csv'))
    tab = pd.read_csv(src); tab = tab[tab.seed == 0] if 'seed' in tab else tab
    meths = [('plug-in', 'plug-in'), ('LTT-FST, l_FI (alpha 0.03)', r'LTT-FST on $\ell_{FI}$'),
             ('ordered FST, lbar (alpha 0.1)', r'ordered FST on $\bar\ell$')]
    cmap = ListedColormap(['#e6e5e0', '#1baf7a', '#eda100', '#d0342c'])
    fig, axs = plt.subplots(2, 4, figsize=(18, 6.4), constrained_layout=True)
    for r, (noise, case) in enumerate(((True, 'noise 15 dB'), (False, 'no noise'))):
        f = folder(sigma, 0, noise)
        t, ev = np.load(os.path.join(DATA, f, 'truth.npz')), np.load(os.path.join(DATA, f, 'eval.npz'))
        cells, bs = t['cells'], t['bs'][:2]
        in_c, in_e = t['pk'][:, 2] >= P_R - 1e-6, ev['pk'][:, 2] >= P_R - 1e-6
        panels = [(r'true $\mathcal{X}_R^3$' + f': {in_e.mean():.2f} of $P_X$', np.where(in_c, 1, 0))]
        for key, lab in meths:
            lam = round(float(tab[(tab.method == key) & (tab.case == case)]['lambda'].iloc[0]) / 0.0025) * 0.0025
            inc_c, inc_e = t['pik'][:, 2] >= 1 - lam - 1e-12, ev['pik'][:, 2] >= 1 - lam - 1e-12
            iou = np.mean(inc_e & in_e) / max(np.mean(inc_e | in_e), 1e-12)
            code = np.where(inc_c & in_c, 1, np.where(in_c, 2, np.where(inc_c, 3, 0)))
            panels.append((f'{lab}, $\\hat\\lambda$ = {lam:.4g}: size {inc_e.mean():.2f}, IoU {iou:.2f}', code))
        for a, (title, v) in zip(axs[r], panels):
            a.scatter(*cells.T, c=v, cmap=cmap, vmin=0, vmax=3, s=4, marker='s')
            a.plot(*bs, 'w^', ms=8, mec='k'); a.set_aspect('equal'); a.set_xticks([]); a.set_yticks([])
            a.set_title(title, fontsize=10)
        axs[r, 0].set_ylabel('noise at 15 dB' if noise else 'no noise', fontsize=11)
    fig.legend(handles=[Patch(color=c_, label=l_) for c_, l_ in zip(['#1baf7a', '#eda100', '#d0342c'],
               [r'in $\hat{\mathcal{X}}$ and $\mathcal{X}_R^3$', r'missed ($\mathcal{X}_R^3$ only)', r'falsely included ($\hat{\mathcal{X}}$ only)'])],
               loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.06), fontsize=11)
    fig.savefig(out, dpi=170, bbox_inches='tight'); print('saved', out)


def fi_example(out=os.path.join(REPORT_FIG, 'powermap_fi_example.png'), alpha=0.03, n=2000, reps=500):
    """k = 3, sigma = 25 m, l_FI at alpha: plug-in, Naive and LTT-FST. Left: one calibration set in which Naive fails, empirical
    and true risk against lambda. Right: true risk at the selected lambda over the 500 calibration sets of the notebook (same
    generator and draw order as draw_cal in ltt_sionna_powermap_gauss.ipynb)."""
    from common import hb_pvalues, ltt_fst
    lams = np.round(np.arange(0, 0.7001, 0.0025), 4); jp = int(np.argmin(np.abs(lams - (1 - P_R))))
    col = {'plug-in': '#a43fbf', 'Naive': '#eb6834', 'LTT-FST': '#2a78d6'}
    sty = {'plug-in': ':', 'Naive': '-.', 'LTT-FST': '--'}
    fig, axs = plt.subplots(2, 2, figsize=(11, 8.4), gridspec_kw=dict(width_ratios=(1.35, 1)))
    for r, (noise, name) in enumerate(((True, 'noise at 15 dB'), (False, 'no noise'))):
        ev = np.load(os.path.join(DATA, folder(25, 0, noise), 'eval.npz'))
        p, pi = ev['pk'][:, 2].astype(float), ev['pik'][:, 2].astype(float)
        Dm = (1 - pi)[:, None] <= lams[None]; E = P_R * (Dm * (1 - p)[:, None]).mean(0)
        rr = np.random.default_rng(2); sel, curves = [], []
        for _ in range(reps):
            i = rr.integers(0, len(p), n); Y = rr.random(n) < p[i]
            R = P_R * (Dm[i] & ~Y[:, None]).mean(0)
            jn = np.flatnonzero(R <= alpha).max(); jl = ltt_fst(hb_pvalues(R, n, alpha))
            sel.append((jn, -1 if jl is None else jl)); curves.append(R)
        sel = np.array(sel); fails = np.flatnonzero(E[sel[:, 0]] > alpha); s = int(fails[0])
        js = {'plug-in': jp, 'Naive': sel[s, 0], 'LTT-FST': sel[s, 1]}
        xmax = 0.3 if noise else 0.14
        a = axs[r, 0]
        a.plot(lams, curves[s], color='#86b6ef', lw=1.5, label=r'empirical risk $\hat R_n(\lambda)$, one calibration set')
        a.plot(lams, E, color='#0d366b', lw=2, label=r'true risk $\mathbb{E}\,\ell_{FI}(\lambda)$')
        a.axhline(alpha, color='#52514e', lw=1, ls='--'); a.text(xmax * 0.99, alpha + 0.002, rf'$\alpha = {alpha}$', ha='right', fontsize=9)
        # label of each method at the top of its line: (height, side); staggered so that close lines do not collide
        place = ({'plug-in': (0.079, 'right'), 'LTT-FST': (0.079, 'left'), 'Naive': (0.066, 'left')} if noise else
                 {'LTT-FST': (0.079, 'right'), 'Naive': (0.079, 'left'), 'plug-in': (0.050, 'left')})
        for m, j in js.items():
            a.axvline(lams[j], color=col[m], ls=sty[m], lw=1.6)
            a.plot(lams[j], E[j], 'o', color=col[m], ms=8, mec='white', mew=1.5, zorder=5)
            y, side = place[m]; dx = xmax * 0.012 * (1 if side == 'left' else -1)
            a.text(lams[j] + dx, y, f'{m}\ntrue risk {E[j]:.3f}', ha=side, va='top', fontsize=8.5, color='#222222',
                   bbox=dict(facecolor='white', edgecolor='none', pad=1.5))
        a.set(xlim=(0, xmax), ylim=(0, 0.085), xlabel=r'$\lambda$', ylabel='risk')
        a.set_title(f'{name}: one calibration set ($n = {n}$)', fontsize=10.5); a.grid(alpha=0.3)
        if r == 0: a.legend(frameon=False, fontsize=8.5, loc='lower right')
        b = axs[r, 1]; w = 0.002; edges = np.arange(0.010, 0.0501, w); mids = edges[:-1] + w / 2
        tops = []
        for k_, (m, jj) in enumerate((('Naive', sel[:, 0]), ('LTT-FST', sel[:, 1]))):
            v = E[jj]; cnt = np.histogram(v, bins=edges)[0]; tops.append(cnt.max())
            b.bar(mids + (k_ - 0.5) * w / 2, cnt, width=w / 2 * 0.85, color=col[m], hatch=None if m == 'Naive' else '///',
                  edgecolor='white', lw=0.5, label=f'{m}: above $\\alpha$ in {np.mean(v > alpha):.0%} of the sets')
        ymax = max(tops) * 1.12
        b.axvline(alpha, color='#52514e', lw=1, ls='--'); b.text(alpha + 0.0004, ymax * 0.97, r'$\alpha$', va='top', fontsize=9)
        pv = E[jp]
        if pv <= edges[-1]:
            b.axvline(pv, color=col['plug-in'], ls=':', lw=2, label=f'plug-in (no data): {pv:.3f}')
        else:
            b.annotate(f'plug-in (no data):\ntrue risk {pv:.3f}', xy=(edges[-1], ymax * 0.55), xytext=(-40, 0), textcoords='offset points',
                       ha='right', va='center', fontsize=8.5, color='#222222',
                       arrowprops=dict(arrowstyle='->', color=col['plug-in'], lw=1.8), annotation_clip=False)
        b.set(xlabel=r'true risk at the selected $\hat\lambda$', ylabel=f'calibration sets (of {reps})', xlim=(edges[0], edges[-1]),
              ylim=(0, ymax))
        b.set_title(f'{name}: over {reps} calibration sets', fontsize=10.5); b.grid(alpha=0.3, axis='y')
        b.legend(frameon=False, fontsize=8.5, loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=1)
    plt.tight_layout(); fig.savefig(out, dpi=200); print('saved', out)


if __name__ == '__main__':
    todo = {'conf_vs_dist': conf_vs_dist, 'sigma_sweep': sigma_sweep, 'p3_hist': p3_hist, 'train_density': train_density,
            'ltt_regions': ltt_regions, 'fi_example': fi_example}
    for k in (todo if sys.argv[1] == 'all' else [sys.argv[1]]):
        todo[k]()
