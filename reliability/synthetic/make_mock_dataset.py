# -*- coding: utf-8 -*-
"""
Numpy stand-in for make_sionna_dataset.py: same output files and fields, from a
simple geometric channel (LOS + one wall reflection + one ground reflection),
so that run_reliability.py can be tested without Sionna. NOT the dataset of the
study: use the Sionna output for results.

Randomness as in the Sionna script: LOS blocked by a car with probability
p_block(x) (higher in the near lane), GPS error, random path phases, thermal noise.

    python reliability/synthetic/make_mock_dataset.py <out_folder>
"""
import json
import os
import sys

import numpy as np

CFG = dict(n_ant=16, n_beams=64, region=(0.0, 60.0, 0.0, 8.0), bs=(30.0, -1.0, 6.0),
           wall_y=12.0, ue_height=1.5, frequency=28e9,
           clusters=[(0.20, 0.50, 3.0, 0.35), (0.55, 0.30, 2.0, 0.25), (0.82, 0.70, 4.0, 0.15)],
           background=0.25, gps_sigma=1.0, tx_power_dbm=20.0, bandwidth=400e6,
           noise_figure_db=9.0, n_pool=8000, n_eval=800, R_eval=300, grid_step=1.0, R_grid=150,
           seed=0)


class Mock:
    def __init__(self, c):
        self.c, self.rng = c, np.random.default_rng(c['seed'])
        self.region, self.bs = c['region'], np.array(c['bs'])
        u = -1 + (2 * np.arange(c['n_beams']) + 1) / c['n_beams']
        self.F = np.exp(1j * np.pi * np.arange(c['n_ant'])[:, None] * u[None]) / np.sqrt(c['n_ant'])
        self.N0 = 1.380649e-23 * 290 * c['bandwidth'] * 10 ** (c['noise_figure_db'] / 10)
        self.Ptx = 10 ** ((c['tx_power_dbm'] - 30) / 10)
        self.lam_c = 3e8 / c['frequency']

    def _clusters_m(self):
        xmin, xmax, ymin, ymax = self.region
        return [(xmin + u * (xmax - xmin), ymin + v * (ymax - ymin), sd, w)
                for u, v, sd, w in self.c['clusters']]

    def density(self, xy):
        xmin, xmax, ymin, ymax = self.region
        d = np.full(len(xy), self.c['background'] / ((xmax - xmin) * (ymax - ymin)))
        for cx, cy, sd, w in self._clusters_m():
            d += w * np.exp(-((xy[:, 0] - cx) ** 2 + (xy[:, 1] - cy) ** 2) / (2 * sd ** 2)) \
                 / (2 * np.pi * sd ** 2)
        return d

    def sample_x(self, n):
        xmin, xmax, ymin, ymax = self.region
        cl = self._clusters_m()
        w = np.array([c[3] for c in cl] + [self.c['background']])
        w = w / w.sum()
        out, got = [], 0
        while got < n:
            m = 2 * (n - got) + 10
            comp = self.rng.choice(len(w), size=m, p=w)
            xy = np.column_stack([self.rng.uniform(xmin, xmax, m), self.rng.uniform(ymin, ymax, m)])
            for k, (cx, cy, sd, _) in enumerate(cl):
                j = comp == k
                xy[j] = self.rng.normal([cx, cy], sd, size=(j.sum(), 2))
            ok = (xy[:, 0] >= xmin) & (xy[:, 0] <= xmax) & (xy[:, 1] >= ymin) & (xy[:, 1] <= ymax)
            out.append(xy[ok])
            got += ok.sum()
        return np.concatenate(out)[:n]

    def channels(self, x):
        """One random draw of h (n, N) for reported positions x."""
        n = len(x)
        xmin, xmax, ymin, ymax = self.region
        z = x + self.rng.normal(0, self.c['gps_sigma'], x.shape)
        z = np.clip(z, [xmin, ymin], [xmax, ymax])
        z3 = np.column_stack([z, np.full(n, self.c['ue_height'])])
        # image sources: direct, wall (y -> 2 wall_y - y), ground (z -> -z)
        imgs = [(z3, 1.0), (z3 * [1, -1, 1] + [0, 2 * self.c['wall_y'], 0], 0.5),
                (z3 * [1, 1, -1], 0.4)]
        p_block = 0.15 + 0.35 * (z[:, 1] < 0.5 * (ymin + ymax))     # near lane: more cars
        h = np.zeros((n, self.c['n_ant']), complex)
        for i, (p, g) in enumerate(imgs):
            d = p - self.bs
            dist = np.linalg.norm(d, axis=1)
            u = d[:, 0] / dist                                        # ULA along x
            amp = g * self.lam_c / (4 * np.pi * dist)
            if i == 0:
                amp = amp * np.where(self.rng.random(n) < p_block, 0.05, 1.0)
            ph = self.rng.uniform(0, 2 * np.pi, n)
            h += (amp * np.exp(1j * ph))[:, None] * \
                 np.exp(-1j * np.pi * np.arange(self.c['n_ant'])[None] * u[:, None])
        return h, z3            # h^T f_m peaks at u_m = u

    def beam_powers(self, h, noisy=True):
        y = np.sqrt(self.Ptx) * h @ self.F
        if noisy:
            y = y + np.sqrt(self.N0 / 2) * (self.rng.standard_normal(y.shape)
                                            + 1j * self.rng.standard_normal(y.shape))
        return np.abs(y) ** 2


def main(out):
    c = CFG
    os.makedirs(out, exist_ok=True)
    M = Mock(c)
    x = M.sample_x(c['n_pool'])
    h, z = M.channels(x)
    P = M.beam_powers(h)
    np.savez_compressed(os.path.join(out, 'pool.npz'), x=x, z=z, best=P.argmax(1).astype(np.int16),
                        pow_db=(10 * np.log10(P) + 30).astype(np.float32),
                        layout=np.arange(len(x)), region=M.region, bs=M.bs)

    def ev(xe, R, name, extra=None):
        best = np.zeros((len(xe), R), np.int16)
        mean_pow = np.zeros((len(xe), c['n_beams']))
        for r in range(R):
            h, _ = M.channels(xe)
            best[:, r] = M.beam_powers(h).argmax(1)
            mean_pow += M.beam_powers(h, noisy=False) / R
        np.savez_compressed(os.path.join(out, f'{name}.npz'), x=xe, best=best, mean_pow=mean_pow,
                            region=M.region, bs=M.bs, **(extra or {}))

    ev(M.sample_x(c['n_eval']), c['R_eval'], 'eval_px')
    xmin, xmax, ymin, ymax = M.region
    s = c['grid_step']
    gx, gy = np.meshgrid(np.arange(xmin + s / 2, xmax, s), np.arange(ymin + s / 2, ymax, s))
    g = np.column_stack([gx.ravel(), gy.ravel()])
    d = M.density(g)
    ev(g, c['R_grid'], 'eval_grid', dict(density=d / d.sum(), grid_shape=np.array(gx.shape)))
    with open(os.path.join(out, 'config.json'), 'w') as f:
        json.dump({**c, 'mock': True, 'region_used': list(M.region), 'bs_used': list(M.bs)}, f,
                  indent=2)
    print(f'mock dataset saved in {out}')


if __name__ == '__main__':
    main(sys.argv[1])
