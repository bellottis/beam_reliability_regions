"""Reliability region of our NN from Sionna power maps (one map per beam and per random layout of cars).

The layouts are split in two independent sets:
    training layouts   (n_train_layouts): beam-train / beam-val samples (x, y) for the NN
    truth layouts      (the others):      q_b(x) per cell, by Monte Carlo over the layouts and the noise
A sample: x uniform over the outdoor cells (+ uniform offset inside the cell), a random layout, one noise draw,
y = argmax_m |sqrt(P_m(x)) + n_m|^2, n_m ~ CN(0, s2), s2 = median best-beam power without cars / 10^(SNR/10).
The true region of the NN is X_R^k = {x : sum_{b in B^k(x)} q_b(x) >= p_R}, B^k(x) its top-k beams.

With SNR_DB = None (third argument 'none') there is no noise: y = argmax_m P_m(x), the strongest beam of the layout, and
the only randomness is the layout of the cars (one draw per layout for the truth).

    python powermap_nn.py rm_simple_street_canyon.npz [out_folder] [snr_db | none] [train_centre sigma] [nn_seed]
    (train_centre 'uniform' with any sigma keeps the uniform density, e.g. to pass an nn_seed)

Optional non-uniform TRAINING density (train_centre 'bs' or 'x,y' in metres, sigma in metres): the cells of the beam-train
and beam-val samples are drawn with weights exp(-|c - centre|^2 / (2 sigma^2)), so the NN learns some positions better than
others. The calibration pool, cval and the evaluation points stay uniform. The main random stream is unchanged (the
weighted cells come from a separate generator), so q, the layouts, pool / eval / cval positions and labels are identical
to the uniform run with the same seed; only the NN, and so rank / pi^k / p^k, change.
Writes truth.npz (cells, q, NN ranking, p^k) and pool.npz (calibration samples from the truth layouts) + maps.
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from original_repo import ORIGINAL_REPO as REPO   # noqa: E402  (train_test_func.py)
sys.path.insert(0, REPO)

KMAX = 32     # ranking, pi^k and p^k are saved for k = 1..KMAX (adaptive k)
TOL = 1e-9    # p^k is a ratio of counts: p = p_R or p = 1 exactly is possible, compare with a tolerance
CFG = dict(n_train_layouts=30, snr_db=15.0, n_tr=6000, n_va=2000, n_pool=20000, n_eval=20000, n_cval=10000, noise_draws=20, p_R=0.9, seed=0)


def main():
    src = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.expanduser('~'), 'Downloads', 'powermap_run')
    os.makedirs(out, exist_ok=True)
    c = dict(CFG)
    if len(sys.argv) > 3:
        c['snr_db'] = None if sys.argv[3].lower() == 'none' else float(sys.argv[3])
    if c['snr_db'] is None:
        c['noise_draws'] = 1                                     # no noise: one sweep per layout is the whole law
    print('SNR:', 'no noise' if c['snr_db'] is None else f'{c["snr_db"]} dB')
    rng = np.random.default_rng(c['seed'])
    d = np.load(src)
    P = d['P']                                                   # (L, M, ny, nx), or (L, M, ny * nx) in the path version
    L, M = P.shape[:2]
    free = d['free']
    cells = d['cells'][free, :2]                                 # (C, 2) cell centres
    cell = float(d['cell'])
    P = P.reshape(L, M, -1)[:, :, free]                          # (L, M, C)
    C = P.shape[2]
    s2 = 0.0 if c['snr_db'] is None else np.median(d['P_empty'].reshape(M, -1)[:, free].max(0)) / 10 ** (c['snr_db'] / 10)
    lay = rng.permutation(L)
    tr_l, tru_l = lay[:c['n_train_layouts']], lay[c['n_train_layouts']:]
    print(f'{src}: {L} layouts ({len(tr_l)} training, {len(tru_l)} truth), {C} outdoor cells of {cell} m, {M} beams')

    def measure(pw, g=None):                                     # pw (n, M) -> (noisy) best beam; g: generator (default rng)
        g = rng if g is None else g
        if c['snr_db'] is None:
            return pw.argmax(1)
        y = np.sqrt(pw) + np.sqrt(s2 / 2) * (g.standard_normal(pw.shape) + 1j * g.standard_normal(pw.shape))
        return (np.abs(y) ** 2).argmax(1)

    # path version (sionna_paths.py): every layout has its own receiver position in every cell, where the channel was computed
    rx_xy = d['rx_xy'].reshape(L, -1, 2)[:, free] if 'rx_xy' in d.files else None
    # receivers inside a car in a layout are not valid samples there (path version with fixed receivers)
    covered = d['covered'].reshape(L, -1)[:, free] if 'covered' in d.files else np.zeros((L, C), bool)
    fixed = rx_xy is not None and np.allclose(rx_xy, rx_xy[:1])  # the same receiver point in every layout
    pts = rx_xy[0].astype(float) if fixed else cells                 # where the truth is exact
    if fixed:
        print(f'fixed receiver points; inside a car in {covered.mean():.3f} of the (layout, point) pairs')

    # optional Gaussian training density over the cells (see the docstring)
    w_tr, centre, sigma = None, None, None
    if len(sys.argv) > 5 and sys.argv[4].lower() != 'uniform':
        centre = d['bs'][:2].astype(float) if sys.argv[4].lower() == 'bs' else np.array(sys.argv[4].split(','), float)
        sigma = float(sys.argv[5])
        w_tr = np.exp(-np.sum((cells - centre) ** 2, 1) / (2 * sigma ** 2))
        w_tr /= w_tr.sum()
        print(f'training density: Gaussian, centre {centre.round(1).tolist()}, sigma {sigma} m; expected beam-train samples '
              f'per cell: max {c["n_tr"] * w_tr.max():.1f}, >= 1 in {np.mean(c["n_tr"] * w_tr >= 1):.2f} of the cells')
    rng_w = np.random.default_rng(c['seed'] + 1000)
    # optional seed of the NN only (7th argument): weights and training / validation samples change, nothing else
    nn_seed = int(sys.argv[6]) if len(sys.argv) > 6 else None

    def samples(n, layouts, w=None, g=None):
        # g: a separate generator for every draw (NN seed); otherwise the main stream (and rng_w for weighted cells)
        G = rng if g is None else g
        ci = G.integers(C, size=n)
        if w is not None:                                          # weighted cells, from a separate generator
            ci = (rng_w if g is None else g).choice(C, size=n, p=w)
        li = G.choice(layouts, n)
        offset = G.uniform(-cell / 2, cell / 2, (n, 2))               # drawn in both versions: the same random sequence
        bad = covered[li, ci]
        while bad.any():                                           # a user cannot stand inside a car: draw again
            ci[bad], li[bad] = G.integers(C, size=bad.sum()), G.choice(layouts, bad.sum())
            bad = covered[li, ci]
        x = cells[ci] + offset if rx_xy is None else rx_xy[li, ci].astype(float)
        return x, measure(P[li, :, ci], g), ci

    # ---- NN on the training layouts
    import beam_predictors as bp
    lo, span = cells.min(0) - cell / 2, np.ptp(cells, 0) + cell
    norm = lambda x: (x - lo) / span
    x_tr, y_tr, _ = samples(c['n_tr'], tr_l, w_tr)
    x_va, y_va, _ = samples(c['n_va'], tr_l, w_tr)
    if nn_seed is not None:                                      # keep the main stream as above, redraw the NN data
        g_nn = np.random.default_rng(10_000 + nn_seed)
        x_tr, y_tr, _ = samples(c['n_tr'], tr_l, w_tr, g_nn)
        x_va, y_va, _ = samples(c['n_va'], tr_l, w_tr, g_nn)
        print(f'NN seed {nn_seed}: new training / validation samples and initialisation; truth and pool unchanged')
    t0 = time.time()
    cwd = os.getcwd()
    os.chdir(REPO)                                               # train_net copies train_test_func.py from here
    pred = bp.train_predictor('NN', norm(x_tr), y_tr, norm(x_va), y_va, out, n_beams=M, refit_on_val=False,
                              seed=c['seed'] if nn_seed is None else nn_seed)
    os.chdir(cwd)
    print(f'NN trained on {len(x_tr)} + {len(x_va)} samples in {time.time() - t0:.0f} s')

    # ---- truth on the other layouts: q_b per cell
    cnt = np.zeros((C, M))
    for _ in range(c['noise_draws']):
        for l in tru_l:
            ok = ~covered[l]
            cnt[np.flatnonzero(ok), measure(P[l].T)[ok]] += 1
    q = cnt / cnt.sum(1, keepdims=True)
    rank = pred.rank(norm(pts))                                  # (C, M) NN ranking at the cell centres / receiver points
    pk = np.cumsum(np.take_along_axis(q, rank, 1), 1)            # pk[:, k-1] = p^k(cell)
    orc = np.cumsum(-np.sort(-q, 1), 1)                          # best possible top-k
    soft = pred.softmax(norm(pts))                               # (C, M) softmax of the NN there
    pik = np.cumsum(np.take_along_axis(soft, rank, 1), 1)        # pik[:, k-1] = pi^k(cell), the NN's confidence
    from scipy.stats import spearmanr
    for k in (1, 3, 5):
        t, s = pk[:, k - 1], pik[:, k - 1]
        XR = t >= c['p_R'] - TOL
        plug = s >= c['p_R']                                     # plug-in region: trust the confidence as it is
        ious = [np.sum(XR & (s >= lam)) / max(np.sum(XR | (s >= lam)), 1) for lam in np.linspace(0, 1, 201)]
        print(f'top-{k}: mean pi^k {s.mean():.3f} vs mean p^k {t.mean():.3f}; plug-in region {plug.mean():.3f} of the cells, '
              f'of which outside X_R {np.mean(~XR[plug]) if plug.any() else 0:.2f} (mean p^k there {t[plug].mean():.2f}); '
              f'Spearman(pi^k, p^k) {spearmanr(s, t)[0]:.2f}; best IoU over thresholds {max(ious):.2f}')
    x_te, y_te, _ = samples(20000, tru_l)
    rk = pred.rank(norm(x_te))
    for k in (1, 3, 5, 10):
        t, o = pk[:, k - 1], orc[:, k - 1]
        XR, XO = t >= c['p_R'] - TOL, o >= c['p_R'] - TOL
        print(f'top-{k:2d}: NN accuracy on 20000 new samples {np.mean((rk[:, :k] == y_te[:, None]).any(1)):.3f}, '
              f'from the truth (mean of p^k over the cells) {t.mean():.3f} (best possible '
              f'{o.mean():.3f}); share of cells: X_R {XR.mean():.3f}, best-possible region {XO.mean():.3f}, '
              f'p = 1 {np.mean(t >= 1 - TOL):.2f}, p = 0 {np.mean(t <= TOL):.2f}, 0.05 < p < 0.95 '
              f'{np.mean((t > .05) & (t < .95)):.2f}')

    # ---- calibration pool from the truth layouts (one layout, one noise draw per sample)
    x_p, y_p, c_p = samples(c['n_pool'], tru_l)
    np.savez_compressed(os.path.join(out, 'truth.npz'), cells=cells, cell=cell, q=q.astype(np.float32),
                        rank=rank.astype(np.int16), pk=pk[:, :KMAX].astype(np.float32), pik=pik[:, :KMAX].astype(np.float32),
                        bs=d['bs'],
                        train_layouts=tr_l, truth_layouts=tru_l, s2=s2,
                        snr_db=np.nan if c['snr_db'] is None else c['snr_db'],
                        train_w=np.full(C, 1 / C) if w_tr is None else w_tr,
                        train_centre=np.full(2, np.nan) if centre is None else centre,
                        train_sigma=np.nan if sigma is None else sigma)
    def nn_at(x, ci=None):
        # NN top-KMAX ranking and pi^k at points x; with their cells ci also the true p^k(x) = sum of q over the NN top-k at x
        sp = pred.softmax(norm(x))
        r = np.argsort(-sp, 1, kind="stable")[:, :KMAX]
        out_ = dict(rank=r.astype(np.int16), pik=np.cumsum(np.take_along_axis(sp, r, 1), 1).astype(np.float32))
        if ci is not None:
            out_['pk'] = np.cumsum(np.take_along_axis(q[ci], r, 1), 1).astype(np.float32)
        return out_

    np.savez_compressed(os.path.join(out, 'pool.npz'), x=x_p, best=y_p.astype(np.int16), cell_idx=c_p, **nn_at(x_p, c_p))
    va = nn_at(x_va)                                             # beam-val (training layouts): for the grid and C_hat
    np.savez_compressed(os.path.join(out, 'train.npz'), x_tr=x_tr, y_tr=y_tr, x_va=x_va, y_va=y_va,
                        rank_va=va['rank'], pik_va=va['pik'])
    # evaluation points: uniform over the outdoor cells (P_X), no labels needed, their true p^k from q
    ci_e = rng.integers(C, size=c['n_eval'])
    x_e = cells[ci_e] + rng.uniform(-cell / 2, cell / 2, (c['n_eval'], 2))
    if fixed:
        x_e = pts[ci_e]                                          # P_X: uniform over the receiver points
    np.savez_compressed(os.path.join(out, 'eval.npz'), x=x_e, cell_idx=ci_e, **nn_at(x_e, ci_e))
    # the setup set: uniform positions from the training layouts, for what LTT fixes before calibration (C_hat, Bonferroni grid,
    # start of the ordered FST); drawn last, so that the pool and the evaluation points above do not change
    x_cv, y_cv, _ = samples(c['n_cval'], tr_l)
    cv = nn_at(x_cv)
    np.savez_compressed(os.path.join(out, 'cval.npz'), x=x_cv, best=y_cv.astype(np.int16), rank=cv['rank'], pik=cv['pik'])

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    for a, k in zip(ax, (1, 3, 5)):
        im = a.scatter(*cells.T, c=pk[:, k - 1], s=4, marker='s', cmap='viridis', vmin=0, vmax=1)
        a.scatter(*cells[pk[:, k - 1] >= c['p_R'] - TOL].T, s=0.6, c='r')
        a.plot(*d['bs'][:2], 'w^', ms=9, mec='k')
        a.set_aspect('equal')
        a.set_title(f'$p^{k}(x)$ of the NN (red: $X_R^{k}$, share {np.mean(pk[:, k - 1] >= c["p_R"] - TOL):.2f})')
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.savefig(os.path.join(out, 'maps.png'), dpi=130, bbox_inches='tight')
    print('saved in', out)


if __name__ == '__main__':
    main()
