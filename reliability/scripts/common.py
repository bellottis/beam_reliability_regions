"""Shared helpers for the power-map scripts (street canyon, Sionna RT).

Data: the run folders written by synthetic/powermap_nn.py, in DATA (default ~/Downloads/powermap_canyon_v2, or the environment
variable POWERMAP_DATA). Seed 0 of a setting is the folder itself, seeds 1-4 are seeds/<folder>_nn<seed>.
"""
import contextlib
import io
import os

import numpy as np
from scipy.special import xlogy
from scipy.stats import binom

DATA = os.path.expanduser(os.environ.get('POWERMAP_DATA', '~/Downloads/powermap_canyon_v2'))
REL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))            # the reliability/ folder
REPORT_FIG = os.path.join(REL, 'report', 'figures')
P_R, DELTA, ALPHA, TOL = 0.9, 0.1, 0.03, 1e-6
M, KMAX = 64, 32                                                               # codebook size, largest reduced sweep
SEEDS = [0, 1, 2, 3, 4]
# lambda grid of the adaptive rule: logarithmic part down to 1e-12 (pi^32 is within 1e-6 of 1), then steps of 0.0025
LAMS_ADAPTIVE = np.unique(np.r_[np.logspace(-12, np.log10(0.0025), 90), np.arange(0, 0.7001, 0.0025)].round(15))


def folder(sigma=25, seed=0, noise=True):
    """Run folder of a training density (sigma in m; None or inf = uniform) and NN seed."""
    base = 'snr15' if noise else 'nonoise'
    if sigma is not None and np.isfinite(sigma):
        base += f'_train_bs_s{sigma:g}'
    return base if seed == 0 else f'seeds/{base}_nn{seed}'


def hb_pvalues(R, n, alpha, B=P_R):
    """Hoeffding-Bentkus p-values of H: E[loss] > alpha, for losses in [0, B] with empirical risks R (float64!)."""
    L, a = np.asarray(R, dtype=float) / B, alpha / B
    h = xlogy(L, L / a) + xlogy(1 - L, (1 - L) / (1 - a))
    p_h = np.where(L < a, np.exp(-n * h), 1.0)
    return np.minimum(1.0, np.minimum(p_h, np.e * binom.cdf(np.ceil(n * L - 1e-9), n, a)))


def ltt_fst(pv, delta=DELTA):
    """Fixed-sequence testing in the given order: index of the last certified hypothesis before the first failure, or None."""
    ok = np.asarray(pv) <= delta
    f = len(ok) if ok.all() else int(np.argmin(ok))
    return f - 1 if f > 0 else None


def load_k64(fold, kmax=KMAX):
    """Float64 files of a run (written by recompute_k64.py): labels Y^k and scores s_k = 1 - pi^k of the calibration reservoir,
    p^k and s_k at the evaluation points and at the cell centres, for k = 1..kmax."""
    L = lambda n: dict(np.load(os.path.join(DATA, fold, f'{n}_k64.npz')))
    pool, ev, tru = L('pool'), L('eval'), L('truth')
    K = np.arange(1, kmax + 1)
    pos = (pool['rank'].astype(int) == pool['best'][:, None]).argmax(1)       # place of b* in the full ranking
    score = lambda pik: np.clip(1 - pik[:, :kmax], 0, 1)
    return dict(K=K, YK=(pos[:, None] < K[None]).astype(np.int8), SK=score(pool['pik']),
                PK_ev=ev['pk'][:, :kmax], SK_ev=score(ev['pik']), x_ev=ev['x'],
                PK_c=tru['pk'][:, :kmax], SK_c=score(tru['pik']), cells=tru['cells'], bs=tru['bs'])


def khat_index(SK, lams):
    """Index into K of k_hat_lambda(x) = min{k : s_k(x) <= lambda} for every lambda (points x lambdas); len(K) = full sweep.
    s_k decreases with k, so the number of k with s_k > lambda is the index of the first k with s_k <= lambda."""
    return np.stack([(SK > l).sum(1) for l in lams], 1).astype(np.int16)


def beams_of(J, K):
    return np.where(J < len(K), K[np.minimum(J, len(K) - 1)], M)


def run_notebook(name, cases, stop, fig_dir, extra_replace=()):
    """Execute the code cells of a notebook of reliability/ up to the first cell containing `stop`, with its CASES replaced by
    `cases` and its figure folder by fig_dir; figures are closed and printed output discarded. Returns the namespace."""
    import matplotlib
    matplotlib.use('Agg')
    import nbformat
    nb = nbformat.read(os.path.join(REL, name), 4)
    os.makedirs(fig_dir, exist_ok=True)
    g, replaced = {}, False
    for c in nb.cells:
        if c.cell_type != 'code':
            continue
        src = c.source
        for line in src.split('\n'):
            if line.startswith('CASES = '):
                src = src.replace(line, 'CASES = ' + repr(cases)); replaced = True
            elif line.startswith('FIG = '):
                src = src.replace(line, f'FIG = {fig_dir!r}')
        for old, new in extra_replace:
            src = src.replace(old, new)
        src = src.replace('plt.show()', 'plt.close("all")')
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                exec(compile(src, name, 'exec'), g)
        except Exception as e:                      # display cells (one calibration set) can fail when nothing is certified
            if stop in src or 'def ' in src:
                raise
            print(f'  skipped a display cell of {name}: {type(e).__name__}: {e}')
        if stop in src:
            assert replaced, 'CASES line not found'
            return g
    raise RuntimeError(f'stop marker {stop!r} not found in {name}')


def long_table(main_tab, index_name):
    """main_tab of a notebook (columns (quantity, case), index method/rule) in long format."""
    t = main_tab.stack('case', future_stack=True) if hasattr(main_tab, 'stack') else main_tab
    return t.reset_index().rename(columns={t.index.names[0]: index_name})
