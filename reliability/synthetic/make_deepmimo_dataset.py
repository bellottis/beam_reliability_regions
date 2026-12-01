"""Synthetic beam dataset with a known reliability region, from a DeepMIMO ray-tracing scenario
(default asu_campus_3p5: one BS, a dense user grid over a whole campus, open areas included).

Same output format as make_sionna_dataset.py, so run_reliability.py works unchanged:
    pool.npz       x (n,2) reported position, z (n,3) true position, best (n,) measured best beam,
                   pow_db (n,M), layout (n,), region, bs
    eval_px.npz    x (n,2) from P_X, best (n,R) best beam of R independent draws, mean_pow (n,M)
    eval_grid.npz  same on a uniform grid, plus density (n,) and grid_shape
    config.json    settings, detected angle convention, noise level

DeepMIMO gives one deterministic ray trace per user position, so the randomness is added here,
on top of its per-path data (no new ray tracing, minutes on a CPU):
    GPS error    true position = the ray-traced user nearest to x + N(0, gps_sigma^2 I)
    fading       an independent uniform phase on every path (cm-scale motion)
    blockage     the LoS path is attenuated by block_db w.p. p_block_los (cars, people),
                 every other path w.p. p_block_nlos
    noise        complex Gaussian on the measured beam outputs; N0 is set so that the median
                 (deterministic) best-beam SNR over the users is snr_db (the absolute power
                 scale of DeepMIMO is not needed)
BS: N-element ULA in the horizontal plane, M-beam oversampled DFT codebook
F[n,m] = exp(j pi n u_m)/sqrt(N), u_m = -1 + (2m+1)/M, u = cos(angle to the array axis).
The array response is built here from the path departure angles (the angle convention,
zenith vs elevation, is detected from the LoS paths and printed).

Run (Colab / Explorer, not needed locally):
    pip install deepmimo scipy matplotlib
    python make_deepmimo_dataset.py --inspect --out dm_run
    python make_deepmimo_dataset.py --out dm_run
"""
import argparse
import json
import os
import time

import numpy as np
from scipy.spatial import cKDTree

CFG = dict(
    scenario='asu_campus_3p5',
    bs_index=0,               # which BS, if the scenario has several
    max_paths=25,
    n_ant=16, n_beams=64,
    codebook='shifted',       # 'shifted': u_m = -1 + (2m+1)/M; 'gob': 3GPP / Sionna DFT grid of beams, u_m = 2m/M
                              # wrapped to [-1, 1) (sionna.phy.mimo.grid_of_beams_dft_ula, oversampling M/N)
    ula_axis_deg=None,        # direction of the ULA axis in the x-y plane; None: broadside
                              # towards the centre of the user area
    gps_sigma=1.0,            # m
    fading=True,
    p_block_los=0.3, p_block_nlos=0.1, block_db=20.0,
    snr_db=15.0,              # median deterministic best-beam SNR
    # density of the reported positions: clusters (cx, cy, sd_m, weight) in metres, or 'auto'
    # (centres at random free positions), + uniform background on the free area
    clusters='auto', n_auto_clusters=3, auto_sd=(8.0, 10.0, 12.0),
    auto_weights=(0.30, 0.25, 0.20),
    background=0.25,
    n_pool=20000,
    n_eval=2000, R_eval=1000,
    grid_stride=2,            # eval grid = every grid_stride-th user-grid line in x and y
    R_grid=400,
    chunk=4000,
    seed=0,
)


class World:
    def __init__(self, cfg):
        import deepmimo as dm
        self.cfg = c = cfg
        self.rng = np.random.default_rng(c['seed'])
        try:
            dm.download(c['scenario'])
        except Exception as e:                       # already there, or offline
            print('download:', e)
        ds = dm.load(c['scenario'], max_paths=c['max_paths'])
        # (a Dataset raises KeyError, not AttributeError, for a missing attribute: no hasattr)
        if type(ds).__name__ == 'MacroDataset':      # several BSs
            print(f'{len(ds)} BSs in the scenario, using index {c["bs_index"]}')
            ds = ds[c['bs_index']]
        get = lambda k: np.asarray(ds[k], dtype=float)
        try:
            freq = ds['rt_params']['frequency']
        except Exception:
            freq = '?'
        rx = get('rx_pos')
        self.bs = get('tx_pos').reshape(-1, 3)[0]
        power, phase = get('power'), get('phase')
        az, el = np.deg2rad(get('aod_az')), np.deg2rad(get('aod_el'))
        inter = np.nan_to_num(get('inter'), nan=-1.0)
        valid_path = ~np.isnan(power) & ~np.isnan(az) & ~np.isnan(el)
        ok = valid_path.any(1)                       # users with at least one path
        print(f'scenario {c["scenario"]}: {len(rx)} users, {ok.sum()} with paths, '
              f'BS at {np.round(self.bs, 1).tolist()}, '
              f'frequency {freq}')

        # angle convention: which unit vector matches tx -> rx for the LoS paths
        los_user = ok & (inter[:, 0] == 0) & valid_path[:, 0]
        d_true = rx[los_user] - self.bs
        d_true /= np.linalg.norm(d_true, axis=1, keepdims=True)
        a0, e0 = az[los_user, 0], el[los_user, 0]
        cand = {'zenith': np.stack([np.sin(e0) * np.cos(a0), np.sin(e0) * np.sin(a0), np.cos(e0)], 1),
                'elevation': np.stack([np.cos(e0) * np.cos(a0), np.cos(e0) * np.sin(a0), np.sin(e0)], 1)}
        score = {k: float(np.mean(np.sum(v * d_true, 1))) for k, v in cand.items()}
        self.convention = max(score, key=score.get)
        print(f'angle convention check on {los_user.sum()} LoS users (mean cos to tx->rx): {score}'
              f' -> {self.convention}')
        if score[self.convention] < 0.95:
            print('WARNING: neither convention matches the LoS geometry well; check the angles')
        if self.convention == 'zenith':
            dirs = np.stack([np.sin(el) * np.cos(az), np.sin(el) * np.sin(az), np.cos(el)], -1)
        else:
            dirs = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)

        # keep the users with paths
        self.z = rx[ok]
        self.amp = np.where(valid_path, 10 ** (np.nan_to_num(power) / 20), 0.0)[ok]
        self.amp /= np.median(self.amp.max(1))       # absolute scale is irrelevant (N0 below)
        self.phase = np.deg2rad(np.nan_to_num(phase))[ok]
        self.is_los = (inter == 0)[ok]
        dirs = np.nan_to_num(dirs)[ok]
        self.tree = cKDTree(self.z[:, :2])
        xs, ys = np.unique(self.z[:, 0]), np.unique(self.z[:, 1])
        self.spacing = float(np.median(np.concatenate([np.diff(xs), np.diff(ys)])))
        self.gx, self.gy = xs, ys
        self.region = (xs.min(), xs.max(), ys.min(), ys.max())

        # ULA axis and direction cosines u of every path
        if c['ula_axis_deg'] is None:
            ctr = np.array([np.mean(self.region[:2]), np.mean(self.region[2:])])
            v = ctr - self.bs[:2]
            beta = np.arctan2(v[1], v[0]) + np.pi / 2
        else:
            beta = np.deg2rad(c['ula_axis_deg'])
        self.ula_axis = np.array([np.cos(beta), np.sin(beta), 0.0])
        self.u = (dirs @ self.ula_axis).astype(np.float32)
        N, M = c['n_ant'], c['n_beams']
        if c.get('codebook', 'shifted') == 'gob':    # DFT grid of beams of 3GPP TS 38.214 / Sionna
            um = (2 * np.arange(M) / M + 1) % 2 - 1   # grid_of_beams_dft_ula(N, M // N): u = 2m/M wrapped
        else:                                        # half-beam shifted grid (campus, New York)
            um = -1 + (2 * np.arange(M) + 1) / M
        self.um = um
        self.F = (np.exp(1j * np.pi * np.arange(N)[:, None] * um[None]) / np.sqrt(N)).astype(np.complex64)
        self.N0 = 1.0
        P = self.beams(np.arange(len(self.z)), stochastic=False)[1]
        self.N0 = float(np.median(P.max(1)) / 10 ** (c['snr_db'] / 10))
        self.n_det_beams = len(np.unique(P.argmax(1)))

    # ---- positions
    def free(self, xy):
        """True where a ray-traced user with paths is within 0.8 grid spacings (not a building)."""
        return self.tree.query(xy, distance_upper_bound=0.8 * self.spacing)[0] < np.inf

    def clusters(self):
        c = self.cfg
        if c['clusters'] != 'auto':
            return [tuple(k) for k in c['clusters']]
        r = np.random.default_rng(c['seed'] + 1000)
        idx = r.choice(len(self.z), c['n_auto_clusters'], replace=False)
        return [(*self.z[i, :2], c['auto_sd'][j % len(c['auto_sd'])],
                 c['auto_weights'][j % len(c['auto_weights'])]) for j, i in enumerate(idx)]

    def density(self, xy):
        xmin, xmax, ymin, ymax = self.region
        d = np.full(len(xy), self.cfg['background'] / ((xmax - xmin) * (ymax - ymin)))
        for cx, cy, sd, w in self.clusters():
            r2 = (xy[:, 0] - cx) ** 2 + (xy[:, 1] - cy) ** 2
            d += w * np.exp(-r2 / (2 * sd ** 2)) / (2 * np.pi * sd ** 2)
        return np.where(self.free(xy), d, 0.0)

    def sample_x(self, n):
        xmin, xmax, ymin, ymax = self.region
        cl = self.clusters()
        w = np.array([k[3] for k in cl] + [self.cfg['background']])
        w = w / w.sum()
        out, got = [], 0
        while got < n:
            m = 4 * (n - got) + 100
            k = self.rng.choice(len(w), m, p=w)
            xy = np.column_stack([self.rng.uniform(xmin, xmax, m), self.rng.uniform(ymin, ymax, m)])
            for j, (cx, cy, sd, _) in enumerate(cl):
                s = k == j
                xy[s] = self.rng.normal([cx, cy], sd, (s.sum(), 2))
            inside = (xy[:, 0] >= xmin) & (xy[:, 0] <= xmax) & (xy[:, 1] >= ymin) & (xy[:, 1] <= ymax)
            xy = xy[inside & self.free(xy)]
            out.append(xy)
            got += len(xy)
        return np.concatenate(out)[:n]

    def true_idx(self, x):
        """GPS error: the ray-traced user nearest to x + noise."""
        return self.tree.query(x + self.rng.normal(0, self.cfg['gps_sigma'], x.shape))[1]

    # ---- beam powers
    def beams(self, zi, stochastic=True):
        """(noisy, noiseless) beam powers (n, M) for true-user indices zi, one draw."""
        c = self.cfg
        N = c['n_ant']
        k = np.arange(N, dtype=np.float32)
        noisy, clean = [], []
        for s in range(0, len(zi), c['chunk']):
            i = zi[s:s + c['chunk']]
            a, ph = self.amp[i], self.phase[i]
            if stochastic:
                if c['fading']:
                    ph = ph + self.rng.uniform(0, 2 * np.pi, ph.shape)
                pb = np.where(self.is_los[i], c['p_block_los'], c['p_block_nlos'])
                a = a * np.where(self.rng.random(a.shape) < pb, 10 ** (-c['block_db'] / 20), 1.0)
            alpha = (a * np.exp(1j * ph)).astype(np.complex64)
            h = np.einsum('np,npk->nk', alpha, np.exp(1j * np.pi * k * self.u[i][:, :, None]))
            y = h @ self.F.conj()
            clean.append(np.abs(y) ** 2)
            if stochastic:
                y = y + np.sqrt(self.N0 / 2) * (self.rng.standard_normal(y.shape)
                                                + 1j * self.rng.standard_normal(y.shape))
            noisy.append(np.abs(y) ** 2)
        return np.concatenate(noisy), np.concatenate(clean)


def run_pool(W, out):
    c = W.cfg
    x = W.sample_x(c['n_pool'])
    zi = W.true_idx(x)
    P, _ = W.beams(zi)
    np.savez_compressed(os.path.join(out, 'pool.npz'), x=x, z=W.z[zi], best=P.argmax(1).astype(np.int16),
                        pow_db=(10 * np.log10(P + 1e-30)).astype(np.float32),
                        layout=np.arange(len(x), dtype=np.int32), region=W.region, bs=W.bs)
    print(f'pool: {len(x)} points saved')


def run_eval(W, out, x, R, name, extra=None, active=None):
    c = W.cfg
    active = np.ones(len(x), bool) if active is None else active
    xa = x[active]
    best = np.zeros((len(x), R), np.int16)
    pow_sum = np.zeros((len(x), c['n_beams']))
    t0 = time.time()
    for r in range(R):
        P, P0 = W.beams(W.true_idx(xa))
        best[active, r] = P.argmax(1)
        pow_sum[active] += P0
        if r % 50 == 0 or r == R - 1:
            el = time.time() - t0
            print(f'  {name} draw {r + 1}/{R}  {el:.0f}s  eta {el / (r + 1) * (R - r - 1):.0f}s', flush=True)
    np.savez_compressed(os.path.join(out, f'{name}.npz'), x=x, best=best, mean_pow=pow_sum / R,
                        region=W.region, bs=W.bs, **(extra or {}))
    print(f'{name}: {len(x)} points ({active.sum()} free) x {R} draws saved')


def grid_points(W):
    s = W.cfg['grid_stride']
    gx, gy = W.gx[::s], W.gy[::s]
    X, Y = np.meshgrid(gx, gy)
    return np.column_stack([X.ravel(), Y.ravel()]), X.shape


def inspect(W, out):
    x = W.sample_x(2000)
    P, P0 = W.beams(W.true_idx(x))
    snr = 10 * np.log10(P0.max(1) / W.N0)
    lines = [f'scenario {W.cfg["scenario"]}: {len(W.z)} users with paths, grid spacing {W.spacing:.2f} m',
             f'region {np.round(W.region, 1).tolist()}, BS {np.round(W.bs, 1).tolist()}, '
             f'ULA axis {np.round(W.ula_axis, 2).tolist()}, angle convention {W.convention}',
             f'clusters (cx, cy, sd, w): {[[round(float(v), 1) for v in k] for k in W.clusters()]}',
             f'LoS users: {W.is_los[:, 0].mean():.2f}; distinct deterministic best beams: '
             f'{W.n_det_beams} of {W.cfg["n_beams"]}',
             f'one draw at 2000 points from P_X: best-beam SNR median {np.median(snr):.1f} dB, '
             f'5% {np.percentile(snr, 5):.1f}; distinct best beams {len(np.unique(P.argmax(1)))}']
    print('\n'.join(lines))
    with open(os.path.join(out, 'inspect.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        Pd = W.beams(np.arange(len(W.z)), stochastic=False)[1]
        fig, axs = plt.subplots(1, 2, figsize=(16, 7))
        axs[0].scatter(*W.z[:, :2].T, s=0.3, c=Pd.argmax(1), cmap='turbo', vmin=0, vmax=W.cfg['n_beams'] - 1)
        axs[0].set_title('users with paths, coloured by deterministic best beam')
        axs[1].scatter(*W.z[:, :2].T, s=0.3, c=W.is_los[:, 0], cmap='coolwarm')
        axs[1].scatter(*x.T, s=2, color='k')
        axs[1].set_title('LoS (red) / NLoS (blue), and 2000 points from P_X (black)')
        for ax in axs:
            ax.plot(*W.bs[:2], 'k^', ms=10)
            ax.set_aspect('equal')
        fig.savefig(os.path.join(out, 'inspect.png'), dpi=110, bbox_inches='tight')
    except Exception as e:
        print('plot skipped:', e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--phases', default='pool,eval_px,eval_grid')
    ap.add_argument('--inspect', action='store_true')
    ap.add_argument('--set', nargs='*', default=[], help='overrides, e.g. gps_sigma=2 snr_db=10')
    args = ap.parse_args()
    cfg = dict(CFG)
    for kv in args.set:
        k, v = kv.split('=', 1)
        cfg[k] = json.loads(v)
    os.makedirs(args.out, exist_ok=True)
    W = World(cfg)
    with open(os.path.join(args.out, 'config.json'), 'w') as f:
        json.dump({**cfg, 'region_used': list(map(float, W.region)), 'bs_used': W.bs.tolist(),
                   'clusters_used': [list(map(float, k)) for k in W.clusters()],
                   'angle_convention': W.convention, 'ula_axis': W.ula_axis.tolist(),
                   'noise_rel': W.N0, 'grid_spacing': W.spacing}, f, indent=2)
    if args.inspect:
        inspect(W, args.out)
        return
    phases = args.phases.split(',')
    if 'pool' in phases:
        run_pool(W, args.out)
    if 'eval_px' in phases:
        run_eval(W, args.out, W.sample_x(cfg['n_eval']), cfg['R_eval'], 'eval_px')
    if 'eval_grid' in phases:
        g, shape = grid_points(W)
        d = W.density(g)
        run_eval(W, args.out, g, cfg['R_grid'], 'eval_grid', active=d > 0,
                 extra=dict(density=d / d.sum(), grid_shape=np.array(shape)))


if __name__ == '__main__':
    main()
