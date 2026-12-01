# -*- coding: utf-8 -*-
"""
Task 2: reliability set estimation for position-aided beam selection,
following Dette, Liu & Yu (2026), "Trustworthy decisions in reliability set
estimation under insufficient model information".

Pipeline (one or several scenarios):
    1. Per scenario, split trajectories into: beam-train | beam-val | pool.
    2. Per scenario, train the beam predictor (NN) on beam-train, pick the best
       epoch on beam-val, and compute k0 on beam-val.
    3. Per scenario, apply it on its pool -> reliability data (x, Y), with
       Y = 1{best beam in top-k0 predicted beams}, and pi(x) (working model).
    4. Pool the reliability data of all scenarios and repeatedly split the
       pooled trajectories at random into rel-train | rel-cal | rel-test.
       Select lambda on rel-cal (one lambda for all scenarios), evaluate on
       rel-test, pooled and per scenario.
       Sets: X_R(lambda) = {x : pi(x) >= 1 - lambda}
         - plug-in:    lambda = 1 - p_R
         - calibrated: lambda* = argmin of the empirical loss (Eq. 4)
         - eq11:       finite-sample CRC threshold (Eq. 11, Theorem 3), with
                       c*_+ estimated on rel-train (upper end of the
                       minimising interval of L_n)
         - eq18:       data-adaptive threshold (Eq. 18, Theorem 5)
       Loss (Eq. 3): l(lambda,x,Y) = 1{pi(x)>=1-lambda, Y=0}
                                     + (1-p_R) 1{pi(x)<1-lambda}
       With calib_unit = 'trajectory', each trajectory is one calibration unit:
       its loss is the mean over its samples, n = n. of trajectories, and all
       measures weight each trajectory equally (exchangeable passes).
       With several scenarios, the guarantee holds for a new pass drawn from
       the same mixture of scenarios, not for each scenario separately.
    Type I risk on rel-test is estimated with Eq. (16):
       R1(lambda) = E L(lambda) - min_lambda E L(lambda)   (Conditions 2-3)
"""

import os
import sys
import time
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline

# jmoraispk/Position-Beam-Prediction (train_test_func.py, Gathered_data_DEV; see original_repo.py). train_net copies
# train_test_func.py from the working directory, so we run from there.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from original_repo import ORIGINAL_REPO as repo_root
sys.path.insert(0, repo_root)
os.chdir(repo_root)
import train_test_func as func

# Task 1 implementation of Dette, Liu & Yu (exact thresholds, grouped versions)
relset_repo = os.path.join(os.path.expanduser('~'), 'OneDrive - Northeastern University',
                           'PAPERS', 'repo')
sys.path.insert(0, relset_repo)
from relset import (EMPTY, group_weights, grouped_c_plus, grouped_crc_adaptive_lambda,
                    grouped_crc_oracle_lambda, grouped_erm_lambda, grouped_loss_path,
                    monotone_loss, plugin_lambda, region_mask, surrogate_loss)

# Folder with the outputs from loader.py:
gathered_data_folder = os.path.join(repo_root, 'Gathered_data_DEV')
# (not inside the repo: its path is too long for Windows' 260 char limit)
save_folder = os.path.join(os.path.expanduser('~'), 'OneDrive - Northeastern University',
                           'Desktop', 'pbp_results', f'reliability_{time.time():.0f}')

# Data
scen_idxs = np.arange(1, 9+1)         # pooled scenarios; [9] = scenario 9 only
n_beams = 64
norm_type = 1
use_cal_pos_for_scen = [3,4,8,9]      # These scenarios needed calibration.

# Splits (fractions of trajectories)
beam_split = [40, 10, 50]             # beam-train, beam-val, reliability pool
rel_split = [0.2, 0.4, 0.4]           # rel-train, rel-cal, rel-test (of pool)
calib_unit = 'trajectory'             # 'trajectory' (exchangeable passes) or
                                      # 'sample' (needs P(Y|x,traj) = P(Y|x))
n_rel_reps = 200                      # random rel-train/cal/test partitions
seed = 0

# Reliability problem
top_k = 'k0'                          # Y = 1{best beam in top-k}. 'k0':
                                      # k0 = ceil(b90) (Sec. 5.2.1), computed
                                      # on beam-val per scenario. Or an int.
b_conf = 0.9                          # cumulative prob. for b(x) (b90)
p_R = 0.9                             # reliability level: P(Y=1|x) >= p_R
alphas_table = [0.01, 0.05, 0.2]      # alpha levels reported in the table
alpha_map = 0.01                      # alpha of the per-scenario plot and map
alphas = np.linspace(0.01, 0.3, 30)   # sweep for the risk vs alpha plot
reliability_model = 'softmax'         # 'softmax': pi(x) = top-k softmax mass
                                      # 'logreg': logistic reg. on (x, mass),
                                      # fitted per scenario on rel-train

# Beam predictor (same as 2-normalize_split_train_test_plot.py)
nodes_per_layer = 256
layers = 3 + 2
train_batch_size = 32
lr = 0.01
decay_L2 = 1e-5
num_epochs = 60
n_bins = 200                          # input quantization (as in script 2)

# Plot colors (categorical slots 1-4 + muted ink)
COLORS = {'plug-in': '#eb6834', 'calibrated': '#1baf7a', 'eq11': '#eda100',
          'eq18': '#2a78d6', 'muted': '#52514e', 'not_cert': '#d3d2cc'}

os.makedirs(save_folder, exist_ok=True)
torch.set_num_threads(1)              # reproducible training on CPU

def split_seqs(seqs, fractions, rng):
    """ Shuffles sequence ids and cuts them according to fractions. """
    seqs = rng.permutation(seqs)
    cuts = np.round(np.cumsum(fractions)[:-1] / np.sum(fractions) * len(seqs))
    return np.split(seqs, cuts.astype(int))

# --------------- Stages 1-2: beam predictor and reliability data -------------
def prepare_scenario(scen_idx):
    """ Trains the beam predictor of one scenario and returns its reliability
        pool: positions, global trajectory ids, Y, top-k0 mass and k0. """
    scen_str = f'scenario{scen_idx}'
    gathered_files = os.listdir(gathered_data_folder)
    loc_str = "loc_cal" if scen_idx in use_cal_pos_for_scen else "loc"

    def load(aux):
        f = [f for f in gathered_files if aux in f][0]
        return np.load(os.path.join(gathered_data_folder, f))

    pos1 = load(f"{scen_str}_unit1_loc")[:,:2]
    pos2 = load(f"{scen_str}_unit2_{loc_str}")[:,:2]
    pwr1 = load(f"{scen_str}_unit1_pwr")
    seq_idx = load(f"{scen_str}_seq_index").astype(int).squeeze()

    pos_norm = func.normalize_pos(pos1, pos2, norm_type)
    # positions in metres (north-south, east-west) from the scenario's corner,
    # for plots with a true aspect ratio
    lat0 = np.deg2rad(pos2[:, 0].mean())
    pos_m = (pos2 - pos2.min(0)) * np.array([111_320, 111_320 * np.cos(lat0)])
    beam_idxs = np.arange(0, pwr1.shape[-1], pwr1.shape[-1] // n_beams)
    beam_data = np.argmax(pwr1[:, beam_idxs], axis=1)

    rng = np.random.default_rng(seed)
    beam_train_seqs, beam_val_seqs, pool_seqs = \
        split_seqs(np.unique(seq_idx), beam_split, rng)
    tr, va, pool = [np.where(np.isin(seq_idx, s))[0]
                    for s in [beam_train_seqs, beam_val_seqs, pool_seqs]]
    print(f'Scenario {scen_idx}: trajectories beam-train/beam-val/pool: '
          f'{len(beam_train_seqs)}/{len(beam_val_seqs)}/{len(pool_seqs)} | '
          f'Samples: {len(tr)}/{len(va)}/{len(pool)}')

    torch.manual_seed(seed)           # (train_net seeds only after the init)
    x_train = np.round(pos_norm[tr] / (1/n_bins)) * (1/n_bins)
    model = func.NN_FCN(2, n_beams, nodes_per_layer, layers)
    model_path = func.train_net(x_train, beam_data[tr], pos_norm[va],
                                beam_data[va],
                                os.path.join(save_folder, f'scen{scen_idx}'),
                                num_epochs, model, train_batch_size,
                                lr, decay_L2, top_stats=[1,2,3,5], rnd_seed=0,
                                fixed_GPU=False, backup_best_model=True,
                                save_all_pred_labels=False, make_plots=False)
    model.load_state_dict(torch.load(model_path))
    model = model.cpu().eval()

    def beam_probs(idx):
        """ Softmax beam probabilities of the trained predictor. """
        with torch.no_grad():
            x = torch.tensor(pos_norm[idx], dtype=torch.float32)
            return torch.softmax(model(x), dim=1).numpy()

    # k0 = ceil(b90): b(x) = min k such that the top-k probabilities sum to
    # >= 0.9. Computed on beam-val (not on the pool): independent of cal/test.
    k = top_k
    if k == 'k0':
        sorted_val = -np.sort(-beam_probs(va), axis=1)
        b_x = np.argmax(np.cumsum(sorted_val, axis=1) >= b_conf, axis=1) + 1
        k = int(np.ceil(b_x.mean()))
        print(f'  b{b_conf*100:.0f} = {b_x.mean():.2f} on beam-val -> k0 = {k}')

    probs = beam_probs(pool)
    ranked = np.argsort(-probs, axis=1)
    Y = np.any(ranked[:, :k] == beam_data[pool][:, None], axis=1).astype(int)
    mass = np.take_along_axis(probs, ranked[:, :k], axis=1).sum(axis=1)
    print(f'  pool P(Y=1) = {Y.mean():.3f} (top-{k} accuracy)')
    return {'x': pos_norm[pool], 'x_m': pos_m[pool],
            'seq': scen_idx * 100000 + seq_idx[pool],
            'Y': Y, 'mass': mass, 'k': np.full(len(pool), k),
            'scen': np.full(len(pool), scen_idx), 'pool_seqs': pool_seqs,
            'rng': rng}

scen_data = [prepare_scenario(s) for s in scen_idxs]
x_rel, xm_rel, seq_rel, Y, topk_mass, k_rel, scen_rel = \
    [np.concatenate([d[key] for d in scen_data])
     for key in ['x', 'x_m', 'seq', 'Y', 'mass', 'k', 'scen']]
# (kept in the order of the beam split, to reproduce single-scenario runs)
pool_seqs = np.concatenate([s * 100000 + d['pool_seqs']
                            for s, d in zip(scen_idxs, scen_data)])
k0s = {s: d['k'][0] for s, d in zip(scen_idxs, scen_data)}
# Single scenario: continue its random stream (reproduces earlier results)
rng = scen_data[0]['rng'] if len(scen_idxs) == 1 \
      else np.random.default_rng(seed + 1)
print(f'Pooled reliability data: {len(pool_seqs)} trajectories, {len(Y)} '
      f'samples, P(Y=1) = {Y.mean():.3f}')
np.savez(os.path.join(save_folder, 'pool_data.npz'), x=x_rel, seq=seq_rel, Y=Y,
         mass=topk_mass, k=k_rel, scen=scen_rel)

def fit_reliability_model(idx):
    """ Returns pi(.) as a function of pool indices. """
    if reliability_model == 'softmax':
        return lambda j: topk_mass[j]
    feats = lambda j: np.column_stack([x_rel[j], topk_mass[j]])
    clfs = {}
    for s in np.unique(scen_rel[idx]):      # positions differ per scenario
        j = idx[scen_rel[idx] == s]
        if len(np.unique(Y[j])) < 2:        # one class only: keep the mass
            continue
        clfs[s] = make_pipeline(PolynomialFeatures(3), StandardScaler(),
                                LogisticRegression(max_iter=2000))
        clfs[s].fit(feats(j), Y[j])
    def pi(j):
        out = topk_mass[j].copy()            # fallback: no rel-train data
        for s, clf in clfs.items():
            m = scen_rel[j] == s
            if m.any():
                out[m] = clf.predict_proba(feats(j[m]))[:, 1]
        return out
    return pi

# ------------------- Stage 3: calibration ------------------------------------
# All thresholds come from relset (exact loss paths, Task 1 code). Scores are
# s(x) = 1 - pi(x), so X_R(lambda) = {s <= lambda}; lambda = EMPTY: empty set.
def groups_of(idx):
    """ Calibration units: trajectories, or one unit per sample. """
    return seq_rel[idx] if calib_unit == 'trajectory' else np.arange(len(idx))

def evaluate(idx, s, lam, c=None):
    """ Test metrics, each unit weighing the same. R1 is estimated with
        Eq. (16): L_test(lambda) - min_gamma L_test(gamma), which holds for
        lambda >= c*_+. Below c*_+ the set is smaller, so R1 <= R1(c*_+) = 0. """
    y, g = Y[idx], groups_of(idx)
    w, _ = group_weights(g)
    inc = region_mask(s, lam)
    u, L = grouped_loss_path(s, y, p_R, g)
    k_min = int(np.argmin(L))
    lo_min = u[k_min - 1] if k_min > 0 else 0.0
    L_lam = w @ surrogate_loss(lam, s, y, p_R)
    cert = w @ inc
    r = {'lambda': lam,
         'R1_hat': max(L_lam - L[k_min], 0.) if lam >= lo_min else 0.,
         'false_incl': w @ (inc & (y == 0)),
         'certified': cert,
         'success_in_set': w @ (inc & (y == 1)) / cert if cert else np.nan,
         'asym_loss': L_lam,
         # Beam sweeps: k0 beams inside the set, all n_beams outside
         'overhead_saved': w @ (inc * (1 - k_rel[idx] / n_beams))}
    if c is not None:
        # Theorem 3 bounds E{mean over a unit of l_up(lambda)} by alpha
        r['sup_loss'] = (w @ monotone_loss(lam, s, y, p_R, c)
                         if lam != EMPTY else np.nan)
    return r

methods = ['plug-in', 'calibrated'] + \
          [f'{m} a={a}' for a in alphas_table for m in ['eq11', 'eq18']]
results = {m: [] for m in methods}
per_scen = {m: {s: [] for s in scen_idxs} for m in methods}
sweep = {m: np.zeros((n_rel_reps, len(alphas), 2)) for m in ['eq11', 'eq18']}
example = None

for rep in range(n_rel_reps):
    rtr, rcal, rte = [np.where(np.isin(seq_rel, s))[0]
                      for s in split_seqs(pool_seqs, rel_split, rng)]
    pi_fn = fit_reliability_model(rtr)
    pi_te = pi_fn(rte)
    s_tr, s_cal, s_te = 1 - pi_fn(rtr), 1 - pi_fn(rcal), 1 - pi_te
    y_cal, g_cal = Y[rcal], groups_of(rcal)
    # c*_+ of Eq. (11): estimated on rel-train (upper end of the minimising
    # interval), independent of rel-cal, so a fixed constant for calibration
    c = grouped_c_plus(s_tr, Y[rtr], p_R, groups_of(rtr))

    lam = {'plug-in': plugin_lambda(p_R),
           'calibrated': grouped_erm_lambda(s_cal, y_cal, p_R, g_cal)}
    for a in alphas_table:
        lam[f'eq11 a={a}'] = grouped_crc_oracle_lambda(s_cal, y_cal, p_R, a, c,
                                                       g_cal)
        lam[f'eq18 a={a}'] = grouped_crc_adaptive_lambda(s_cal, y_cal, p_R, a,
                                                         g_cal)
    n_cal = group_weights(g_cal)[1]
    for m in methods:
        results[m].append({'n_cal': n_cal, 'c_plus': c,
            **evaluate(rte, s_te, lam[m], c if m.startswith('eq11') else None)})

    # Same (pooled) lambda, evaluated on the test trajectories of each scenario
    if len(scen_idxs) > 1:
        for sc in scen_idxs:
            sel = scen_rel[rte] == sc
            if not sel.any():
                continue
            for m in methods:
                per_scen[m][sc].append(evaluate(rte[sel], s_te[sel], lam[m]))

    for a_idx, a in enumerate(alphas):
        for m, l in [('eq11', grouped_crc_oracle_lambda(s_cal, y_cal, p_R, a, c,
                                                        g_cal)),
                     ('eq18', grouped_crc_adaptive_lambda(s_cal, y_cal, p_R, a,
                                                          g_cal))]:
            r = evaluate(rte, s_te, l)
            sweep[m][rep, a_idx] = r['R1_hat'], r['certified']

    if rep == 0:
        example = (rte, pi_te, lam)

# ------------------------------- Report --------------------------------------
keys = ['lambda', 'R1_hat', 'false_incl', 'certified', 'success_in_set',
        'asym_loss', 'overhead_saved']
summary = {m: {k: np.nanmean([r[k] for r in results[m]])
               for k in results[m][0]} for m in methods}
n_cal = summary['plug-in']['n_cal']
scen_str = ','.join(map(str, scen_idxs))
lines = [f'Scenarios {scen_str} | Y = 1{{best beam in top-k0}}, k0 = '
         + ', '.join(f'{s}:{k}' for s, k in k0s.items()) +
         f' | p_R = {p_R} | pi = {reliability_model} | {n_rel_reps} rel-splits',
         f'Calibration unit: {calib_unit} (n_cal = {n_cal:.0f}); measures are '
         f'{calib_unit}-weighted; c*_+ (estimated on rel-train) = '
         f'{summary["plug-in"]["c_plus"]:.3f}',
         f'{"method":<14}' + ''.join(f'{k:>15}' for k in keys)
         + f'{"sup_loss(Th.3)":>15}']
for m in methods:
    s = summary[m]
    lines.append(f'{m:<14}' + ''.join(f'{s[k]:15.4f}' for k in keys)
                 + (f'{s["sup_loss"]:15.4f}' if 'sup_loss' in s else ''))
lines.append('lambda = -1: empty set (nothing certified). R1_hat = '
             'L_test(lambda) - min L_test (Eq. 16).')

if len(scen_idxs) > 1:
    # Per scenario: mean over the splits where it has test trajectories
    n_traj = {s: len(d['pool_seqs']) for s, d in zip(scen_idxs, scen_data)}
    scen_summary = {m: {s: {k: np.nanmean([r[k] for r in per_scen[m][s]])
                            for k in ['R1_hat', 'certified']}
                        for s in scen_idxs} for m in methods}
    lines += ['', 'Per scenario (pooled lambda): R1_hat / certified',
              f'{"scenario":<10}{"pool traj":>10}{"k0":>4}' +
              ''.join(f'{m:>22}' for m in methods)]
    for s in scen_idxs:
        lines.append(f'{s:<10}{n_traj[s]:>10}{k0s[s]:>4}' + ''.join(
            f'{scen_summary[m][s]["R1_hat"]:>13.4f} /{scen_summary[m][s]["certified"]:6.3f}'
            for m in methods))

print('\n'.join(lines))
with open(os.path.join(save_folder, 'summary.txt'), 'w') as fp:
    fp.write('\n'.join(lines) + '\n')
np.savez(os.path.join(save_folder, 'results.npz'), alphas=alphas,
         **{f'sweep_{m}': v for m, v in sweep.items()},
         **{f'{m}_{k}': [r[k] for r in results[m]]
            for m in methods for k in results[m][0]})

# ------------------------------- Plots ---------------------------------------
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': COLORS['muted'], 'axes.grid': True,
                     'grid.color': '#e6e5e0', 'grid.linewidth': 0.8})
labels = {'eq11': r'Eq. (11) $\hat\lambda^\diamond$',
          'eq18': r'Eq. (18) $\hat\lambda^\dagger$'}
title = (f'Scenario{"s" if len(scen_idxs) > 1 else ""} {scen_str}: '
         f'top-$k_0$ reliability, $p_R$={p_R}, {calib_unit}-level '
         f'calibration ($n_{{cal}}$={n_cal:.0f})')

# 1- Estimated Type I risk and certified fraction vs alpha
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
for ax, j, ylabel in zip(axs, [0, 1], [r'Test Type I risk $\hat R_1$ (Eq. 16)',
                                       'Fraction certified']):
    for m in ['eq11', 'eq18']:
        mean = sweep[m][:, :, j].mean(0)
        lo, hi = np.percentile(sweep[m][:, :, j], [10, 90], axis=0)
        ax.fill_between(alphas, lo, hi, color=COLORS[m], alpha=0.15, lw=0)
        ax.plot(alphas, mean, '-o', color=COLORS[m], lw=2, ms=4,
                label=f'{labels[m]} (mean, 10-90%)')
    for m in ['plug-in', 'calibrated']:
        ax.axhline(summary[m]['R1_hat' if j == 0 else 'certified'],
                   color=COLORS[m], lw=2, ls='--', label=m)
    if j == 0:
        ax.plot(alphas, alphas, color=COLORS['muted'], lw=1, ls=':',
                label=r'target $\alpha$')
    ax.set_xlabel(r'$\alpha$')
    ax.set_ylabel(ylabel)
axs[0].legend(frameon=False, fontsize=8)
fig.suptitle(title, fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(save_folder, 'risk_vs_alpha.pdf'))
fig.savefig(os.path.join(save_folder, 'risk_vs_alpha.png'), dpi=150)

if len(scen_idxs) > 1:
    # 2- Per scenario, with the pooled lambda (alpha_map)
    show = ['plug-in', 'calibrated', f'eq18 a={alpha_map}']
    xs = np.arange(len(scen_idxs))
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, ylabel in zip(axs, ['R1_hat', 'certified'],
                               [r'Test Type I risk $\hat R_1$ (Eq. 16)',
                                'Fraction certified']):
        for i, m in enumerate(show):
            v = [scen_summary[m][s][key] for s in scen_idxs]
            ax.plot(xs + (i - 1) * 0.18, v, 'o', ms=8,
                    color=COLORS[m.split(' ')[0]],
                    label=m.replace(' a=', r', $\alpha$='))
        if key == 'R1_hat':
            ax.axhline(alpha_map, color=COLORS['muted'], lw=1, ls=':',
                       label=rf'$\alpha$ = {alpha_map}')
        ax.set_xticks(xs, [f'{s}\n({n_traj[s]})' for s in scen_idxs])
        ax.set_xlabel('scenario (pool trajectories)')
        ax.set_ylabel(ylabel)
    axs[0].legend(frameon=False, fontsize=8)
    fig.suptitle(title + ', pooled $\\lambda$', fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(save_folder, 'per_scenario.pdf'))
    fig.savefig(os.path.join(save_folder, 'per_scenario.png'), dpi=150)
else:
    # 2- Certified positions on ONE rel-test split (the first), in metres with
    # equal axes. Eq. 11 is shown at the largest table level, where it certifies.
    from matplotlib.colors import LinearSegmentedColormap
    rte, pi_te, lam = example
    w_te = group_weights(seq_rel[rte])[0]          # trajectory weights, as in tables
    pos = xm_rel[rte]
    a11 = max(alphas_table)
    map_methods = ['plug-in', 'calibrated', f'eq11 a={a11}', f'eq18 a={alpha_map}']
    names = {'plug-in': 'plug-in', 'calibrated': 'calibrated',
             f'eq11 a={a11}': rf'Eq. (11), $\alpha$={a11}',
             f'eq18 a={alpha_map}': rf'Eq. (18), $\alpha$={alpha_map}'}
    span = np.ptp(pos, 0)                          # the road is long and thin
    fig, axs = plt.subplots(5, 1, figsize=(10, 0.8 + 5 * (0.5 + 8.6 * span[1] / span[0])),
                            sharex=True, sharey=True)
    for ax, m in zip(axs, map_methods):
        s = region_mask(1 - pi_te, lam[m])
        ax.scatter(*pos[~s].T, s=8, color=COLORS['not_cert'], label='full sweep')
        ax.scatter(*pos[s].T, s=8, color=COLORS[m.split(' ')[0]],
                   label=f'certified (top-$k_0$ sweep)')
        fail = s & (Y[rte] == 0)
        ax.scatter(*pos[fail].T, s=30, marker='x', color='#0b0b0b', lw=1.2,
                   label='certified but $Y=0$')
        lam_s = 'empty' if lam[m] == EMPTY else f'{lam[m]:.3f}'
        ax.set_title(f'{names[m]}: $\\lambda$ = {lam_s}, '
                     f'{100 * (w_te @ s):.0f}% certified', fontsize=10, loc='left')
    # last panel: the working model itself, which decides what is certified
    ramp = LinearSegmentedColormap.from_list('blue', ['#cde2fb', '#2a78d6', '#0d366b'])
    sc_ = axs[4].scatter(*pos.T, s=8, c=pi_te, cmap=ramp, vmin=0.8, vmax=1)
    axs[4].set_title(r'working model $\pi(x)$ (top-$k_0$ softmax mass); a sample is '
                     r'certified when $\pi(x) \geq 1-\lambda$', fontsize=10, loc='left')
    cax = axs[4].inset_axes([1.015, 0.0, 0.015, 1.0])   # keeps the panel width
    cb = fig.colorbar(sc_, cax=cax)
    cb.set_label(r'$\pi(x)$ ($\leq$ 0.8 shown as 0.8)', fontsize=8)
    for ax in axs:
        ax.set_aspect('equal', adjustable='box')
        ax.set_ylabel('east-west (m)')
    axs[-1].set_xlabel('north-south (m)')
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, 0.985), markerscale=1.5)
    fig.suptitle(f'Scenario {scen_str}: test samples of one random split '
                 f'({len(np.unique(seq_rel[rte]))} trajectories). $\\lambda$ and '
                 'percentages are for this split, not the table averages.',
                 fontsize=10, y=0.999)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(save_folder, 'certified_map.pdf'), bbox_inches='tight')
    fig.savefig(os.path.join(save_folder, 'certified_map.png'), dpi=150, bbox_inches='tight')

print(f'Saved in {save_folder}')
