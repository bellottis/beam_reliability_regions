# -*- coding: utf-8 -*-
"""
Beam predictors of Morais et al. (2023), as in 2-normalize_split_train_test_plot.py:

    'NN':  fully connected network (func.NN_FCN), trained with func.train_net;
           the best epoch is chosen on beam-val by top-1 accuracy.
    'KNN': the beams of the n nearest training positions, ordered by number of
           votes (func.mode_list).
    'LT':  lookup table, n x n grid on [0,1]^2; the beams of the training samples
           in the cell of x, ordered by number of occurrences (func.mode_list).

Every predictor returns a full ranking of the M beams at each position. KNN and LT
only rank the beams they have seen (at most n for KNN); the remaining beams follow
in the order of their overall frequency in the training set, so that top-k is
defined for every k. (The reference code stops at the beams seen, i.e. counts a
miss, and draws a random beam in an empty cell.)

As in the reference code, KNN and LT are trained on beam-train + beam-val once
n is chosen; the NN uses beam-val only to choose the epoch.

    pred = train_predictor('KNN', x_tr, y_tr, x_va, y_va, folder)
    ranked = pred.rank(x)            # (n_samples, M) beam indices, best first
"""

import os
import copy
import numpy as np
import torch

try:
    import train_test_func as func
except ImportError:                 # in jmoraispk/Position-Beam-Prediction, not in this repository
    import sys
    from original_repo import ORIGINAL_REPO
    sys.path.append(ORIGINAL_REPO)
    import train_test_func as func

# NN hyperparameters (same as 2-normalize_split_train_test_plot.py)
NN_PARAMS = dict(nodes_per_layer=256, layers=3 + 2, train_batch_size=32, lr=0.01,
                 decay_L2=1e-5, num_epochs=60, n_bins=200)
# candidate n chosen on beam-val by top-1 accuracy
KNN_GRID = np.arange(1, 101)
LT_GRID = np.arange(5, 71)


def complete_ranking(partial, fallback):
    """Ranking of all beams: those of `partial` first, then the others in the
    order of `fallback`."""
    rest = fallback[~np.isin(fallback, partial)]
    return np.concatenate([partial, rest]).astype(int)


def topk_accuracy(ranked, y, ks):
    """Fraction of samples whose best beam is among the top-k ranked, for each k."""
    pos = np.argmax(ranked == y[:, None], axis=1)        # rank of the best beam (0 = top-1)
    return np.array([np.mean(pos < k) for k in ks])


class KNN:
    def __init__(self, n, n_beams):
        self.n, self.n_beams = int(n), n_beams

    def fit(self, x, y):
        self.x, self.y = np.asarray(x), np.asarray(y)
        self.fallback = np.argsort(-np.bincount(self.y, minlength=self.n_beams), kind='stable')
        return self

    def neighbours(self, x, chunk=1000, return_dist=False):
        """Indices of the n nearest training positions, closest first (and their distances)."""
        idx, dist = [], []
        for i in range(0, len(x), chunk):
            d = np.sqrt(((x[i:i + chunk, None, :] - self.x[None]) ** 2).sum(-1))
            j = np.argsort(d, axis=1)[:, :self.n]
            idx.append(j)
            dist.append(np.take_along_axis(d, j, axis=1))
        idx, dist = np.concatenate(idx), np.concatenate(dist)
        return (idx, dist) if return_dist else idx

    def rank(self, x):
        nb = self.neighbours(np.asarray(x))
        return np.array([complete_ranking(func.mode_list(self.y[j]), self.fallback) for j in nb])

    def kernel_probs(self, x):
        """Beam probabilities from Gaussian-kernel weighted votes of the n neighbours, with
        the adaptive bandwidth h(x) = distance to the n-th neighbour (continuous in x,
        unlike the raw vote shares, which are multiples of 1/n). Used for the confidence
        only; the ranking is that of rank()."""
        nb, d = self.neighbours(np.asarray(x), return_dist=True)
        h = np.maximum(d[:, -1:], 1e-12)
        w = np.exp(-d ** 2 / (2 * h ** 2))
        probs = np.zeros((len(nb), self.n_beams))
        np.add.at(probs, (np.repeat(np.arange(len(nb)), self.n), self.y[nb].ravel()), w.ravel())
        return probs / probs.sum(1, keepdims=True)


class LookupTable:
    def __init__(self, n, n_beams):
        self.n, self.n_beams = int(n), n_beams
        self.bin_size = np.array([1, 1]) / [self.n, self.n]

    def cell(self, x):
        """Cell index of each position, as func.pos_to_bin (x1 index + n * x2 index)."""
        ij = np.floor(np.minimum(np.asarray(x), 1 - 1e-9) / self.bin_size).astype(int)
        return np.clip(ij[:, 0] + self.n * ij[:, 1], 0, self.n * self.n - 1)

    def fit(self, x, y):
        self.y = np.asarray(y)
        self.cells = self.cell(x)
        self.fallback = np.argsort(-np.bincount(self.y, minlength=self.n_beams), kind='stable')
        self.table = [complete_ranking(func.mode_list(self.y[self.cells == c]), self.fallback)
                      for c in range(self.n * self.n)]
        return self

    def rank(self, x):
        return np.array([self.table[c] for c in self.cell(x)])


class NN:
    def __init__(self, n_beams, seed=0, **params):
        self.n_beams, self.seed = n_beams, seed
        self.p = {**NN_PARAMS, **params}

    def fit(self, x_tr, y_tr, x_va, y_va, folder):
        p = self.p
        torch.manual_seed(self.seed)
        model = func.NN_FCN(2, self.n_beams, p['nodes_per_layer'], p['layers'])
        x_q = np.round(x_tr / (1 / p['n_bins'])) * (1 / p['n_bins'])    # input quantisation
        path = func.train_net(x_q, y_tr, x_va, y_va, folder, p['num_epochs'], model,
                              p['train_batch_size'], p['lr'], p['decay_L2'],
                              top_stats=[1, 2, 3, 5], rnd_seed=0, fixed_GPU=False,
                              backup_best_model=True, save_all_pred_labels=False,
                              make_plots=False)
        self.model = copy.deepcopy(model)
        self.model.load_state_dict(torch.load(path))
        self.model = self.model.cpu().eval()
        return self

    def logits(self, x):
        with torch.no_grad():
            return self.model(torch.tensor(np.asarray(x), dtype=torch.float32)).numpy()

    def softmax(self, x):
        z = self.logits(x)
        z = np.exp(z - z.max(1, keepdims=True))
        return z / z.sum(1, keepdims=True)

    def rank(self, x):
        # as func.test_net: beams sorted by activation strength
        return np.argsort(-self.logits(x), axis=1, kind='stable')


def beam_probs(pred, x):
    """Beam probabilities p_m(x) used for the confidence: softmax (NN), kernel-weighted
    votes (KNN)."""
    if isinstance(pred, NN):
        return pred.softmax(x)
    if isinstance(pred, KNN):
        return pred.kernel_probs(x)
    raise ValueError('confidence defined for NN and KNN only')


def select_n(cls, grid, x_tr, y_tr, x_va, y_va, n_beams):
    """Top-1 accuracy on beam-val for each n of the grid; the best n (smallest if tied)."""
    acc = np.array([topk_accuracy(cls(n, n_beams).fit(x_tr, y_tr).rank(x_va), y_va, [1])[0]
                    for n in grid])
    return int(grid[np.argmax(acc)]), acc


def train_predictor(name, x_tr, y_tr, x_va, y_va, folder, n_beams=64, n=None,
                    refit_on_val=True, seed=0):
    """Train one predictor. For KNN and LT, n is chosen on beam-val unless given
    (the validation curve is kept in pred.val_curve), then the predictor is refitted
    on beam-train + beam-val if refit_on_val."""
    if name == 'NN':
        torch.set_num_threads(1)                   # reproducible training on CPU
        pred = NN(n_beams, seed).fit(x_tr, y_tr, x_va, y_va, os.path.join(folder, 'NN'))
        pred.val_curve = None
        return pred
    cls, grid = {'KNN': (KNN, KNN_GRID), 'LT': (LookupTable, LT_GRID)}[name]
    if n is None:
        n, acc = select_n(cls, grid, x_tr, y_tr, x_va, y_va, n_beams)
        curve = (grid, acc)
    else:
        curve = None
    if refit_on_val:
        x_tr, y_tr = np.concatenate([x_tr, x_va]), np.concatenate([y_tr, y_va])
    pred = cls(n, n_beams).fit(x_tr, y_tr)
    pred.val_curve = curve
    return pred
