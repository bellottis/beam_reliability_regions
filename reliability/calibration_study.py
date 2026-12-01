# -*- coding: utf-8 -*-
"""
Calibration study of the Task 2 plan (task2_plan_v2.tex, Sections 2.6 and 4).

The working model is the predictor's own top-k0 confidence c(x); the score is
s(x) = 1 - c(x) and a threshold lambda certifies {x : s(x) <= lambda}. The thresholds
are those of Dette, Liu & Yu, from the Task 1 package relset:

    Plug-in     lambda = 1 - p_R
    Calibrated  argmin of L_n, Eq. (4)
    Eq. (18)    data-adaptive conformal rule
(the finite-sample rule, Eq. (11), needs the unknown constant c+ and is not used)

All set sizes and risks are under P_X, the law of a calibration point (a random sample
of a random pass): every sample of pass t has weight 1 / (|t| n_pass).

    Approach A (semi-synthetic): truth eta_ref, simulated labels, exact metrics.
    Approach B (real labels): calibration and test passes of the pool.
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.model_selection import GroupKFold

relset_repo = os.path.join(os.path.expanduser('~'), 'OneDrive - Northeastern University',
                           'PAPERS', 'repo')
sys.path.insert(0, relset_repo)
from relset import (EMPTY, crc_adaptive_lambda, erm_lambda, group_weights,  # noqa: E402
                    loss_path, plugin_lambda, region_mask)


# ----------------------------- Labels and scores -----------------------------
def success_label(ranked, beam, k0):
    """Y = 1 if the measured best beam is among the k0 highest-ranked beams."""
    return np.any(ranked[:, :k0] == beam[:, None], axis=1).astype(int)


def top_k0_confidence(probs, ranked, k0):
    """c(x): total probability of the k0 beams that are swept. For the NN these are the
    k0 most probable beams; for the KNN the ranking is the unweighted vote, so the swept
    beams need not be the k0 largest kernel-weighted probabilities."""
    return np.take_along_axis(probs, ranked[:, :k0], axis=1).sum(1)


def b_tau(probs, tau=0.9):
    """b(x) = smallest number of most probable beams whose probabilities sum to tau."""
    c = np.cumsum(-np.sort(-probs, axis=1), axis=1)
    return np.argmax(c >= tau - 1e-12, axis=1) + 1


def score_stats(s, w, lam=None, window=1e-3):
    """Regularity of the score under P_X (Condition 3'): number of distinct values, the
    largest P_X-share in a window of the given width, and the density near lam."""
    o = np.argsort(s)
    ss, cw = s[o], np.r_[0, np.cumsum(w[o])]
    j = np.searchsorted(ss, ss + window, side='right')
    share = cw[j] - cw[np.arange(len(ss))]
    k = int(np.argmax(share))
    out = {'distinct': len(np.unique(s)), 'n': len(s), 'max_share': share[k],
           'at_score': ss[k], 'range_lo': ss[0], 'range_hi': ss[-1]}
    if lam is not None:
        out['density_near_lambda'] = w @ (np.abs(s - lam) <= 0.01) / 0.02
    return out


# ------------------------- Weighted loss path (exact) -------------------------
class LossPath:
    """Exact path of the weighted surrogate loss
        L(lambda) = sum_j w_j [ v_j I(s_j <= lambda) + (1 - p_R) I(s_j > lambda) ],
    with v_j = 1 - eta(x_j) (expected loss under a known truth) or v_j = I(Y_j = 0)
    (observed loss). Same knots and conventions as relset.loss_path; c_plus is the
    upper end of the largest minimising interval, as relset.grouped_c_plus."""

    def __init__(self, s, v, w, p_R):
        o = np.argsort(s, kind='stable')
        self.u, first = np.unique(s[o], return_index=True)
        inc = np.r_[0, first[1:], len(s)]
        cw, cv = np.r_[0, np.cumsum(w[o])], np.r_[0, np.cumsum(w[o] * v[o])]
        self.L = np.round(cv[inc] + (1 - p_R) * (cw[-1] - cw[inc]), 12)
        self.Lmin = self.L.min()
        mins = np.flatnonzero(self.L <= self.Lmin)
        self.k_first, self.k_last = int(mins[0]), int(mins[-1])
        self.c_plus = float(self.u[self.k_last]) if self.k_last < len(self.u) else 1.0

    def index(self, lam):
        return 0 if lam == EMPTY else int(np.searchsorted(self.u, lam, side='right'))


# ---------------------------------- Truth ------------------------------------
def eta_knn(pos, y, seq, grid, n_folds=5):
    """Reference success probability for Approach A: P_X-weighted mean of Y over the N
    nearest pool samples, with N chosen by pass-wise cross-validation of the weighted
    log-loss. Returns eta at every sample, the chosen N and the CV curve."""
    w = group_weights(seq)[0]
    grid = np.asarray(grid)
    kmax = int(grid.max())
    oof = np.empty((len(grid), len(y)))
    for tr, te in GroupKFold(n_folds).split(pos, groups=seq):
        _, nb = cKDTree(pos[tr]).query(pos[te], k=kmax)
        wn, yn = w[tr][nb], y[tr][nb]
        cw, cwy = np.cumsum(wn, 1), np.cumsum(wn * yn, 1)
        oof[:, te] = (cwy[:, grid - 1] / cw[:, grid - 1]).T
    p = np.clip(oof, 1e-3, 1 - 1e-3)
    logloss = -(w * (y * np.log(p) + (1 - y) * np.log(1 - p))).sum(1)
    n_best = int(grid[np.argmin(logloss)])
    _, nb = cKDTree(pos).query(pos, k=n_best)
    eta = (w[nb] * y[nb]).sum(1) / w[nb].sum(1)
    return eta, n_best, (grid, logloss)


def reliability_curve(p, y, seq, n_bins=10, n_boot=200, rng=None):
    """Reliability diagram under P_X: bins of equal P_X mass in the confidence p; in each
    bin the mean p, the success rate of y and a 95% bootstrap interval over passes.
    Also the expected calibration error sum_b P_X(b) |rate_b - mean p_b|."""
    rng = np.random.default_rng() if rng is None else rng
    w = group_weights(seq)[0]
    o = np.argsort(p, kind='stable')
    cw = np.cumsum(w[o])
    edges = np.unique(p[o][np.searchsorted(cw, np.linspace(0, 1, n_bins + 1)[1:-1])])
    b = np.searchsorted(edges, p, side='right')
    passes, t_idx = np.unique(seq, return_inverse=True)
    nb = len(edges) + 1
    S, N, P = np.zeros((len(passes), nb)), np.zeros((len(passes), nb)), np.zeros((len(passes), nb))
    np.add.at(S, (t_idx, b), w * y)
    np.add.at(N, (t_idx, b), w)
    np.add.at(P, (t_idx, b), w * p)
    W = rng.multinomial(len(passes), np.full(len(passes), 1 / len(passes)), size=n_boot)
    with np.errstate(invalid='ignore', divide='ignore'):
        rb = (W @ S) / (W @ N)
    mass, rate, conf = N.sum(0), S.sum(0) / N.sum(0), P.sum(0) / N.sum(0)
    lo, hi = np.nanpercentile(rb, [2.5, 97.5], axis=0)
    curve = pd.DataFrame({'mass': mass, 'mean pi': conf, 'rate': rate, 'lo': lo, 'hi': hi})
    return curve, float(mass @ np.abs(rate - conf))


def boundary_mass(eta, w, p_R, delta=0.05):
    return w @ (np.abs(eta - p_R) < delta)


def cell_truth(pos, y, seq, p_R, n_grid=20, n_boot=200, rng=None):
    """Cell-wise truth on real labels: success rate of each cell of an n_grid x n_grid
    grid under P_X, with a 95% bootstrap interval over passes. A cell is in (+1) if the
    interval lies above p_R, out (-1) if below, undecided (0) otherwise. Returns the
    status and the rate of the cell of every sample."""
    rng = np.random.default_rng() if rng is None else rng
    ij = np.clip((pos * n_grid).astype(int), 0, n_grid - 1)
    cell = ij[:, 0] + n_grid * ij[:, 1]
    passes, t_idx, cnt = np.unique(seq, return_inverse=True, return_counts=True)
    a = 1.0 / cnt[t_idx]                                     # within-pass weight
    S = np.zeros((len(passes), n_grid ** 2))
    N = np.zeros_like(S)
    np.add.at(S, (t_idx, cell), a * y)
    np.add.at(N, (t_idx, cell), a)
    with np.errstate(invalid='ignore', divide='ignore'):
        rate = S.sum(0) / N.sum(0)
        W = rng.multinomial(len(passes), np.full(len(passes), 1 / len(passes)), size=n_boot)
        rb = (W @ S) / (W @ N)
    lo, hi = np.nanpercentile(rb, [2.5, 97.5], axis=0)
    status = np.where(lo > p_R, 1, np.where(hi < p_R, -1, 0))
    status[N.sum(0) == 0] = 0
    return status[cell], rate[cell]


# --------------------------------- Thresholds ---------------------------------
def thresholds(s, y, p_R, alphas):
    """All rules on one calibration set. Returns {(rule, alpha): lambda}; alpha is NaN
    for the rules without a level, and lambda = EMPTY when nothing is certified."""
    out = {('Plug-in', np.nan): plugin_lambda(p_R),
           ('Calibrated', np.nan): erm_lambda(s, y, p_R)}
    for a in alphas:
        out[('Eq. 18', a)] = crc_adaptive_lambda(s, y, p_R, a)
    return out


def smallest_alpha(s, y, p_R):
    """Smallest level at which Eq. (18) certifies anything on one calibration set:
    alpha_min = (1 - L_n(lambda*)) / (n + 1)."""
    return (1 - loss_path(s, y, p_R)[1].min()) / (len(s) + 1)


def _draw_one_per_pass(members, passes, rng):
    return np.array([members[t][rng.integers(len(members[t]))] for t in passes])


# --------------------------------- Approach A ---------------------------------
def approach_A(s, eta, seq, p_R, k0, n_beams, alphas, n_reps=500, n_cal=100, rng=None):
    """Semi-synthetic study on the pool. In every repetition: n_cal passes drawn with
    replacement, one random sample each, labels Y ~ Bern(eta); thresholds from these
    points; metrics computed exactly over all pool samples with the P_X weights."""
    rng = np.random.default_rng() if rng is None else rng
    w = group_weights(seq)[0]
    in_true = eta >= p_R
    pop = LossPath(s, 1 - eta, w, p_R)
    members = [np.flatnonzero(seq == t) for t in np.unique(seq)]
    gap1, gap2, fail = np.clip(p_R - eta, 0, None), np.clip(eta - p_R, 0, None), 1 - eta
    save = 1 - k0 / n_beams
    rows, amin = [], []
    for r in range(n_reps):
        idx = _draw_one_per_pass(members, rng.integers(len(members), size=n_cal), rng)
        ys = (rng.random(n_cal) < eta[idx]).astype(int)
        ss = s[idx]
        amin.append({'rep': r, 'alpha_min': smallest_alpha(ss, ys, p_R)})
        for (rule, a), lam in thresholds(ss, ys, p_R, alphas).items():
            inc = region_mask(s, lam)
            cert = w @ inc
            rows.append({'rep': r, 'rule': rule, 'alpha': a, 'lambda': lam,
                         'empty': lam == EMPTY, 'certified': cert,
                         'R1': w @ (gap1 * inc), 'R2': w @ (gap2 * ~inc),
                         'S-diff': w @ (inc != in_true),
                         'overhead': cert * save, 'overhead_net': cert * save - w @ (fail * inc)})
    info = {'min_EL': pop.Lmin, 'alpha_min_pop': (1 - pop.Lmin) / (n_cal + 1),
            'reliable_share': w @ in_true}
    return pd.DataFrame(rows), pd.DataFrame(amin), info


# --------------------------------- Approach B ---------------------------------
def approach_B(s, y, seq, pos, p_R, k0, n_beams, alphas, n_reps=200, n_cal=100,
               n_grid=20, n_boot=200, rng=None, keep_split=0):
    """Real labels. In every repetition the pool passes are split at random into n_cal
    calibration passes (one random sample each) and test passes (all samples, P_X
    weights). The masks of the repetition `keep_split` are returned for the maps."""
    rng = np.random.default_rng() if rng is None else rng
    passes = np.unique(seq)
    members = [np.flatnonzero(seq == t) for t in passes]
    save = 1 - k0 / n_beams
    rows, amin, kept = [], [], None
    for r in range(n_reps):
        perm = rng.permutation(len(passes))
        idx = _draw_one_per_pass(members, perm[:n_cal], rng)
        te = np.concatenate([members[t] for t in perm[n_cal:]])
        wt = group_weights(seq[te])[0]
        s_te, y_te = s[te], y[te]
        status, rate = cell_truth(pos[te], y_te, seq[te], p_R, n_grid, n_boot, rng)
        decided = status != 0
        amin.append({'rep': r, 'alpha_min': smallest_alpha(s[idx], y[idx], p_R)})
        lams = thresholds(s[idx], y[idx], p_R, alphas)
        if r == keep_split:
            kept = {'test': te, 'lambdas': lams}
        for (rule, a), lam in lams.items():
            inc = region_mask(s_te, lam)
            cert, miss = wt @ inc, wt @ (inc & (y_te == 0))
            rows.append({'rep': r, 'rule': rule, 'alpha': a, 'lambda': lam,
                         'empty': lam == EMPTY, 'certified': cert,
                         'miss_rate': miss / cert if cert > 0 else np.nan,
                         'overhead': cert * save, 'overhead_net': cert * save - miss,
                         'S-diff_cells': (wt @ (decided & (inc != (status == 1)))) / (wt @ decided),
                         'R1_cells': wt @ (inc * (status == -1) * np.clip(p_R - rate, 0, None)),
                         'undecided': 1 - wt @ decided})
    return pd.DataFrame(rows), pd.DataFrame(amin), kept


# ------------------------- Adaptive number of beams --------------------------
# One reliability set per k of a grid K, X_R^k = {eta_k >= p_R} with
# eta_k(x) = P(b* in Top-k(x) | x), and at each position the smallest k that certifies it:
#     k_hat(x) = min{k in K : s_k(x) <= lambda_k},   n_beams (full sweep) if none.
# The ideal rule k*(x) uses eta_k instead. k_hat < k* is a Type I error at x and
#     R1 = E[(p_R - eta_{k_hat}(X))_+]  <=  sum_k R1^k,
# so Eq. (18) at alpha / |K| for every k bounds R1 by alpha ('Eq. 18 Bonf.').
def monotone_eta(eta):
    """The top-k sets are nested, so eta_k is non-decreasing in k; estimates made
    separately for each k (columns) are made so by a running maximum."""
    return np.maximum.accumulate(eta, axis=1)


def first_certified(S, lams, ks, n_beams):
    """k_hat at every point, and its column in K (len(K) for the full sweep)."""
    inc = np.column_stack([region_mask(S[:, j], lam) for j, lam in enumerate(lams)])
    j = np.where(inc.any(1), np.argmax(inc, axis=1), len(ks))
    return np.r_[ks, n_beams][j], j


def ideal_k(eta, p_R, ks, n_beams):
    """k*(x) = min{k in K : eta_k(x) >= p_R}, n_beams if none; and its column."""
    ok = np.column_stack([eta >= p_R, np.ones(len(eta), dtype=bool)])
    j = np.argmax(ok, axis=1)
    return np.r_[ks, n_beams][j], j


def aps_lambda(S, Y, alpha):
    """Conformal APS (Romano, Sesia & Candes 2020) restricted to K: one threshold lambda
    for every k, k_hat = min{k : s_k <= lambda}. A point is covered iff the score of the
    largest set of K that misses b* is above lambda; with e_i that score (+inf if the
    first set of K contains b*), lambda just below the floor((n+1) alpha)-th smallest e_i
    gives P(b* not in Top-k_hat(X)) <= alpha. EMPTY (full sweep) if that rank is 0."""
    n = len(S)
    j = np.where(Y.any(1), np.argmax(Y, axis=1), Y.shape[1])
    e = np.sort(np.column_stack([np.full(n, np.inf), S])[np.arange(n), j])
    m = int(np.floor((n + 1) * alpha))
    return EMPTY if m == 0 else float(np.nextafter(e[m - 1], -np.inf))


def adaptive_thresholds(S, Y, p_R, alphas, aps_alphas=()):
    """Thresholds of every rule for every k (columns of S and Y) on one calibration set:
    {(rule, alpha): [lambda_k for k in K]}. 'Eq. 18' runs every k at alpha, 'Eq. 18 Bonf.'
    at alpha / |K|, 'APS' shares one lambda over K."""
    nk = S.shape[1]
    per_k = [thresholds(S[:, j], Y[:, j], p_R, list(alphas) + [a / nk for a in alphas])
             for j in range(nk)]
    out = {}
    for key in per_k[0]:
        rule, a = key
        if rule == 'Eq. 18' and not np.any(np.isclose(a, alphas)):
            continue
        out[key] = [t[key] for t in per_k]
    for a in alphas:
        out[('Eq. 18 Bonf.', a)] = [t[('Eq. 18', a / nk)] for t in per_k]
    for a in aps_alphas:
        out[('APS', a)] = [aps_lambda(S, Y, a)] * nk
    return out


ADAPTIVE_ONLY = ('Eq. 18 Bonf.', 'APS')      # rules defined for k_hat only, not for fixed k


def _schemes(S, lams, ks, n_beams, k_fixed):
    """k_hat of the adaptive rule and of the fixed rule (k_fixed if certified, else the
    full sweep) from the same thresholds; columns refer to K (len(K) = full sweep)."""
    jf = int(np.flatnonzero(ks == k_fixed)[0])
    yield 'adaptive', first_certified(S, lams, ks, n_beams)
    kh, j = first_certified(S[:, [jf]], [lams[jf]], ks[[jf]], n_beams)
    yield f'fixed k={k_fixed}', (kh, np.where(j == 0, jf, len(ks)))


def approach_A_adaptive(S, eta, seq, p_R, ks, n_beams, alphas, k_fixed=7, n_reps=500,
                        n_cal=100, rng=None, aps_alphas=()):
    """Approach A for k_hat. S and eta have one column per k of ks (scores, eta_ref).
    The labels of a calibration point are nested, Y_k = I(U < eta_k) with one uniform U,
    as the real ones (b* in Top-k implies b* in Top-k' for k' > k)."""
    rng = np.random.default_rng() if rng is None else rng
    ks, eta = np.asarray(ks), monotone_eta(eta)
    w = group_weights(seq)[0]
    eta1 = np.column_stack([eta, np.ones(len(eta))])          # full sweep: eta = 1
    jf = int(np.flatnonzero(ks == k_fixed)[0])
    star = {'adaptive': ideal_k(eta, p_R, ks, n_beams)[0],
            f'fixed k={k_fixed}': np.where(eta[:, jf] >= p_R, k_fixed, n_beams)}
    members = [np.flatnonzero(seq == t) for t in np.unique(seq)]
    rows = []
    for r in range(n_reps):
        idx = _draw_one_per_pass(members, rng.integers(len(members), size=n_cal), rng)
        ys = (rng.random(n_cal)[:, None] < eta[idx]).astype(int)
        for (rule, a), lams in adaptive_thresholds(S[idx], ys, p_R, alphas, aps_alphas).items():
            for scheme, (kh, j) in _schemes(S, lams, ks, n_beams, k_fixed):
                if rule in ADAPTIVE_ONLY and scheme != 'adaptive':
                    continue
                e, ks_ = eta1[np.arange(len(j)), j], star[scheme]
                rows.append({'rep': r, 'scheme': scheme, 'rule': rule, 'alpha': a,
                             'beams': w @ kh, 'R1': w @ np.clip(p_R - e, 0, None),
                             'under': w @ (kh < ks_), 'over': w @ (kh > ks_),
                             'excess beams': w @ np.clip(kh - ks_, 0, None),
                             'S-diff': w @ (kh != ks_), 'miss': w @ (1 - e),
                             'full sweep': w @ (kh == n_beams)})
    info = {f'E[k*] {sc}': w @ k for sc, k in star.items()}
    info['miss of k*'] = w @ (1 - eta1[np.arange(len(eta)), ideal_k(eta, p_R, ks, n_beams)[1]])
    return pd.DataFrame(rows), info


def approach_B_adaptive(S, Y, seq, p_R, ks, n_beams, alphas, k_fixed=7, n_reps=200,
                        n_cal=100, rng=None, aps_alphas=()):
    """Approach B for k_hat: real labels (columns of Y, one per k of ks), n_cal random
    calibration passes (one sample each) and the other passes as test (P_X weights)."""
    rng = np.random.default_rng() if rng is None else rng
    ks = np.asarray(ks)
    passes = np.unique(seq)
    members = [np.flatnonzero(seq == t) for t in passes]
    Y1 = np.column_stack([Y, np.ones(len(Y), dtype=int)])
    rows = []
    for r in range(n_reps):
        perm = rng.permutation(len(passes))
        idx = _draw_one_per_pass(members, perm[:n_cal], rng)
        te = np.concatenate([members[t] for t in perm[n_cal:]])
        wt = group_weights(seq[te])[0]
        for (rule, a), lams in adaptive_thresholds(S[idx], Y[idx], p_R, alphas, aps_alphas).items():
            for scheme, (kh, j) in _schemes(S[te], lams, ks, n_beams, k_fixed):
                if rule in ADAPTIVE_ONLY and scheme != 'adaptive':
                    continue
                rows.append({'rep': r, 'scheme': scheme, 'rule': rule, 'alpha': a,
                             'beams': wt @ kh, 'miss': wt @ (Y1[te][np.arange(len(te)), j] == 0),
                             'full sweep': wt @ (kh == n_beams)})
    return pd.DataFrame(rows)


# --------------------------------- Summaries ----------------------------------
def med_iqr(x, digits=4):
    x = np.asarray(x, dtype=float)
    if np.all(np.isnan(x)):
        return '--'
    q1, q2, q3 = np.nanpercentile(x, [25, 50, 75])
    return f'{q2:.{digits}f} ({q3 - q1:.{digits}f})'


def summarise(df, metrics, by=('rule', 'alpha'), mean_of=('R1',), digits=4):
    """Median (IQR) of each metric over the repetitions, and the mean of `mean_of`."""
    g = df.groupby(list(by), dropna=False, sort=False)
    out = g[list(metrics)].agg(lambda x: med_iqr(x, digits))
    for m in mean_of:
        if m in df:
            out[f'mean {m}'] = g[m].mean().round(digits)
    return out
