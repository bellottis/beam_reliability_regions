# -*- coding: utf-8 -*-
"""
Synthetic position -> best-beam dataset with Sionna RT (run on Explorer, GPU).

System: one BS with an N-element ULA (N = n_ant) and an oversampled DFT codebook
of M = n_beams beams; single-antenna UEs anywhere in a Sionna scene (outside the buildings).

Stochasticity, all inside the simulation (same process for pool and evaluation,
so P(Y = 1 | x) is a well-defined conditional of the generative model):
    1. cars:      before every solve, n_cars added cars (Sionna low_poly_car, metal): each is present
                  w.p. p_car at a uniform free position with a uniform heading
                  (blockage and extra reflections);
    2. GPS error: the dataset stores the reported position x; the UE is at
                  z = x + e, e ~ N(0, gps_sigma^2 I_2);
    3. fading:    z is also jittered by U[-jitter, jitter]^3 (a few wavelengths),
                  which changes the relative phases of the paths;
    4. noise:     measured beam powers |sqrt(P_tx) h^T f_m + n_m|^2,
                  n_m ~ CN(0, kTB NF).

Points are i.i.d. from a non-uniform density over the whole scene (Gaussian clusters +
uniform background): many points where the NN will learn well, few elsewhere.

Outputs (in --out):
    config.json
    pool.npz       x (n,2) reported position, z (n,3) true position, best (n,),
                   pow_db (n,M) measured beam powers, layout (n,) car-layout id
                   -> split locally into beam-train / beam-val / cal / test
    eval_px.npz    x (n,2) drawn from the same density, best (n,R) best beam of
                   R independent draws, mean_pow (n,M) E[P_m | x] (linear, noiseless)
                   -> true p(x) = mean_r 1{best_r in top-k(x)}, under P_X
    eval_grid.npz  same on a uniform grid (for maps), plus density (n,) weights
    inspect.png / inspect.txt  (--inspect)

Usage:
    python make_sionna_dataset.py --inspect --out run0      # check geometry first
    python make_sionna_dataset.py --smoke   --out smoke     # tiny end-to-end run
    python make_sionna_dataset.py           --out run0      # full run
    python make_sionna_dataset.py --out run0 --phases eval_px --set R_eval=800

Bank mode (much faster; --phases bank writes all three files):
    python make_sionna_dataset.py --out run0 --phases bank [--set n_layouts=200 rx_step=1.0]
The per-draw mode above solves once per pool point (pool_batch=1) and once per eval draw.
The bank mode traces n_layouts random car layouts once each, with receivers on a fixed grid
of the free area, and builds every draw from them: a uniform layout per draw, the true
position = nearest grid receiver to x + GPS error, fading = an independent uniform phase per
path (instead of the jitter), thermal noise as above. n_layouts * ceil(n_receivers / rx_chunk)
solves in total; pool points stay i.i.d. given the bank. See run_bank.
"""

import argparse
import glob
import importlib
import json
import os
import sys
import time

import numpy as np

# GPU by default; --cpu: LLVM (from `conda install -c conda-forge llvmdev`). As in
# certified-beam-regions/sionna/generate_maps.py, which runs on Explorer.
CPU = '--cpu' in sys.argv
if 'DRJIT_LIBLLVM_PATH' not in os.environ and os.environ.get('CONDA_PREFIX'):
    _llvm = sorted(glob.glob(os.path.join(os.environ['CONDA_PREFIX'], 'lib', 'libLLVM*.so*')))
    if _llvm:
        os.environ['DRJIT_LIBLLVM_PATH'] = _llvm[0]
import mitsuba as mi      # noqa: E402
if CPU:
    mi.set_variant('llvm_ad_mono_polarized')
import sionna.rt as rt    # noqa: E402
if CPU:
    mi.set_variant('llvm_ad_mono_polarized')     # sionna.rt selects CUDA when available
from sionna.rt import (ITURadioMaterial, PathSolver, PlanarArray, Receiver,   # noqa: E402
                       SceneObject, Transmitter, load_scene)

CFG = dict(
    scene='simple_street_canyon',   # any built-in Sionna scene (munich, etoile, florence, ...)
                                    # or a path to a scene .xml; it gives buildings + ground only
    frequency=28e9,
    n_ant=16,                 # BS ULA elements (N)
    n_beams=64,               # codebook size (M), oversampled DFT
    bs_pattern='iso',         # omnidirectional BS elements: serves the whole scene
    bs=None,                  # [x, y, z] in m; None: scene centre, 5 m above the tallest building
    ue_height=1.5,            # m
    region=None,              # [xmin, xmax, ymin, ymax] in m; None: the whole scene (buildings' extent)
    exclude_buildings=True,   # no UE inside a building footprint (no path there without refraction)
    n_cars=15,                # our own cars (Sionna's low_poly_car, metal), placed at random
                              # free positions with random heading before every solve
    car_ring=None,            # [cx, cy, r_min, r_max] in m: cars on a ring (roundabout) instead,
                              # heading along it, e.g. [-127, 37, 60, 110] for etoile
    # density of the reported positions: clusters (u, v, sd_m, weight), u,v in [0,1]
    # = position relative to the region, sd in metres; + uniform background
    clusters=[(0.20, 0.50, 3.0, 0.35), (0.55, 0.30, 2.0, 0.25), (0.82, 0.70, 4.0, 0.15)],
    background=0.25,
    gps_sigma=1.0,            # m, GPS error
    jitter=0.05,              # m, micro-jitter (fading)
    p_car=0.7,                # probability that a car is present in a draw
    tx_power_dbm=20.0,
    bandwidth=400e6,
    noise_figure_db=9.0,
    max_depth=3,
    samples_per_src=1_000_000,
    n_pool=20000,             # i.i.d. labelled points (one draw each)
    pool_batch=1,             # points per solve (they share a car layout); 1 = exactly i.i.d.
    n_eval=2000, R_eval=400,  # points from P_X x draws, for the true p(x)
    grid_step=0.5, R_grid=200,
    seed=0,
    # bank mode (--phases bank, see run_bank): all three files from n_layouts solves in total
    n_layouts=200,            # car layouts, each ray-traced once
    rx_step=1.0,              # m, receiver grid of the free area; true position = nearest grid receiver
    rx_chunk=5000,            # receivers per solve (GPU memory)
    pair_chunk=20000,         # (point, draw) pairs per numpy batch
    n_shards=1, shard=0,      # bank mode over several jobs (Slurm array): this job traces
                              # the layouts l = shard mod n_shards
)
SMOKE = dict(n_pool=40, pool_batch=10, n_eval=30, R_eval=5, grid_step=4.0, R_grid=3,
             n_layouts=3, rx_step=6.0)


# ------------------------------------------------------------------ helpers
def to_np3(p):
    return np.array(p, dtype=float).reshape(-1)[:3]


def p3(v):
    return mi.Point3f(float(v[0]), float(v[1]), float(v[2]))


def fix_materials(scene):
    """ITU models exist only on some bands (e.g. the grounds up to 10 GHz): an ITU material
    undefined at the frequency takes the concrete model (from generate_maps.py)."""
    mod = importlib.import_module('sionna.rt.radio_materials.itu_material')
    orig = mod.itu_material
    if getattr(orig, '_concrete_fallback', False):
        return
    done = set()

    def lookup(name, f):
        try:
            return orig(name, f)
        except ValueError:
            if name not in done:
                done.add(name)
                print(f'  ITU material {name!r} undefined at {f / 1e9:g} GHz: concrete model')
            return orig('concrete', f)

    lookup._concrete_fallback = True
    mod.itu_material = lookup


def bboxes(scene):
    """name -> (min, max) corners of every object."""
    out = {}
    for n, o in scene.objects.items():
        b = o.mi_mesh.bbox()
        out[n] = (np.array([float(v) for v in b.min]), np.array([float(v) for v in b.max]))
    return out


def dft_codebook(n_ant, n_beams):
    """F[n, m] = exp(j pi n u_m) / sqrt(N), u_m = -1 + (2m+1)/M (sin of the beam angle)."""
    u = -1 + (2 * np.arange(n_beams) + 1) / n_beams
    return np.exp(1j * np.pi * np.arange(n_ant)[:, None] * u[None]) / np.sqrt(n_ant)


class World:
    def __init__(self, cfg):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg['seed'])
        self.scene = load_scene(getattr(rt.scene, cfg['scene'], cfg['scene']))
        fix_materials(self.scene)
        self.scene.frequency = cfg['frequency']
        self.scene.tx_array = PlanarArray(num_rows=1, num_cols=cfg['n_ant'],
                                          vertical_spacing=0.5, horizontal_spacing=0.5,
                                          pattern=cfg['bs_pattern'], polarization='V')
        self.scene.rx_array = PlanarArray(num_rows=1, num_cols=1, vertical_spacing=0.5,
                                          horizontal_spacing=0.5, pattern='iso',
                                          polarization='V')
        # objects of the scene: ground (flat, large) and buildings (top > 3 m)
        self.bb = bboxes(self.scene)
        span = max(hi[0] - lo[0] for lo, hi in self.bb.values())
        ground = {n for n, (lo, hi) in self.bb.items()
                  if hi[2] - lo[2] < 0.5 and hi[0] - lo[0] > 0.5 * span}
        self.build = [n for n, (lo, hi) in self.bb.items() if n not in ground and hi[2] > 3.0]
        self.roof_top = max([self.bb[n][1][2] for n in self.build], default=10.0)
        self.ground_z = max([self.bb[n][1][2] for n in ground], default=0.0)
        # our cars (as in Sionna's mobility tutorial): named objects, so they can be moved
        mat = ITURadioMaterial('car-material', 'metal', thickness=0.01)
        self.cars = [SceneObject(fname=rt.scene.low_poly_car, name=f'car-{i}', radio_material=mat)
                     for i in range(cfg['n_cars'])]
        if self.cars:
            self.scene.edit(add=self.cars)
            b = self.cars[0].mi_mesh.bbox()
            self.car_half_h = 0.5 * (float(b.max[2]) - float(b.min[2]))
        objs = self.build or [n for n in self.bb if n not in ground] or list(self.bb)
        lo = np.min([self.bb[n][0] for n in objs], 0)
        hi = np.max([self.bb[n][1] for n in objs], 0)
        self.region = tuple(cfg['region']) if cfg['region'] is not None else \
            (lo[0], hi[0], lo[1], hi[1])
        xmin, xmax, ymin, ymax = self.region
        self.bs = np.array(cfg['bs'], float) if cfg['bs'] is not None else \
            np.array([0.5 * (xmin + xmax), 0.5 * (ymin + ymax), hi[2] + 5.0])
        self.scene.add(Transmitter(name='bs', position=self.bs.tolist()))
        self.F = dft_codebook(cfg['n_ant'], cfg['n_beams'])
        kT = 1.380649e-23 * 290
        self.N0 = kT * cfg['bandwidth'] * 10 ** (cfg['noise_figure_db'] / 10)    # W
        self.Ptx = 10 ** ((cfg['tx_power_dbm'] - 30) / 10)                        # W
        self.solver = PathSolver()
        self.n_rx = 0

    def inside_building(self, xy):
        """True under a roof: a vertical ray cast down at (x, y) first hits a surface higher
        than 3 m. Exact for any mesh (also merged building blocks, whose bounding box can
        cover most of the scene). Cars (<= 3 m) and the ground do not count."""
        if not self.cfg['exclude_buildings'] or len(xy) == 0:
            return np.zeros(len(xy), bool)
        f = lambda v: mi.Float(np.ascontiguousarray(v, dtype=np.float32))
        o = mi.Point3f(f(xy[:, 0]), f(xy[:, 1]), f(np.full(len(xy), self.roof_top + 50.0)))
        si = self.scene.mi_scene.ray_intersect(mi.Ray3f(o, mi.Vector3f(0.0, 0.0, -1.0)))
        hit = np.array(si.is_valid(), dtype=bool).reshape(-1)
        z = np.array(si.p.z, dtype=float).reshape(-1)
        return hit & (z > 3.0)

    def height_map(self, step):
        """Top surface height (m) on a grid over the region (ray cast down; 0 = ground, nan =
        nothing hit). Gives the street/square layout also for merged building meshes."""
        xmin, xmax, ymin, ymax = self.region
        gx, gy = np.arange(xmin, xmax, step), np.arange(ymin, ymax, step)
        X, Y = np.meshgrid(gx, gy)
        f = lambda v: mi.Float(np.ascontiguousarray(v.ravel(), dtype=np.float32))
        o = mi.Point3f(f(X), f(Y), f(np.full(X.size, self.roof_top + 50.0)))
        si = self.scene.mi_scene.ray_intersect(mi.Ray3f(o, mi.Vector3f(0.0, 0.0, -1.0)))
        hit = np.array(si.is_valid(), dtype=bool)
        z = np.where(hit, np.array(si.p.z, dtype=float), np.nan)
        return gx, gy, z.reshape(X.shape)

    # ---- density of the reported positions
    def _clusters_m(self):
        xmin, xmax, ymin, ymax = self.region
        return [(xmin + u * (xmax - xmin), ymin + v * (ymax - ymin), sd, w)
                for u, v, sd, w in self.cfg['clusters']]

    def density(self, xy):
        """Unnormalised density of the mixture on the region (truncated by rejection)."""
        xmin, xmax, ymin, ymax = self.region
        d = np.full(len(xy), self.cfg['background'] / ((xmax - xmin) * (ymax - ymin)))
        for cx, cy, sd, w in self._clusters_m():
            r2 = (xy[:, 0] - cx) ** 2 + (xy[:, 1] - cy) ** 2
            d += w * np.exp(-r2 / (2 * sd ** 2)) / (2 * np.pi * sd ** 2)
        return np.where(self.inside_building(xy), 0.0, d)

    def sample_x(self, n):
        xmin, xmax, ymin, ymax = self.region
        cl = self._clusters_m()
        w = np.array([c[3] for c in cl] + [self.cfg['background']])
        w = w / w.sum()
        out, got, tries = [], 0, 0
        while got < n:
            tries += 1
            if tries > 50:
                raise SystemExit(f'sample_x: only {got} of {n} points accepted after 50 rounds: '
                                 'the region is (almost) all inside buildings. Check inspect.txt, '
                                 'set region=[...] or exclude_buildings=false with --set.')
            m = 2 * (n - got) + 10
            comp = self.rng.choice(len(w), size=m, p=w)
            xy = np.column_stack([self.rng.uniform(xmin, xmax, m), self.rng.uniform(ymin, ymax, m)])
            for k, (cx, cy, sd, _) in enumerate(cl):
                j = comp == k
                xy[j] = self.rng.normal([cx, cy], sd, size=(j.sum(), 2))
            ok = (xy[:, 0] >= xmin) & (xy[:, 0] <= xmax) & (xy[:, 1] >= ymin) & \
                 (xy[:, 1] <= ymax) & ~self.inside_building(xy)
            out.append(xy[ok])
            got += ok.sum()
        return np.concatenate(out)[:n]

    # ---- stochastic parts
    def draw_cars(self):
        """Each car: present w.p. p_car at a uniform free position of the region (not under
        a roof) with a uniform heading, else removed (below the ground)."""
        if not self.cars:
            return
        xmin, xmax, ymin, ymax = self.region
        ring = self.cfg.get('car_ring')         # [cx, cy, r_min, r_max]: cars on a roundabout
        xy, head = np.zeros((0, 2)), np.zeros(0)
        while len(xy) < len(self.cars):
            m = 4 * len(self.cars)
            if ring is None:
                c = np.column_stack([self.rng.uniform(xmin, xmax, m), self.rng.uniform(ymin, ymax, m)])
                h = self.rng.uniform(0, 2 * np.pi, m)
            else:                               # uniform angle and radius, heading along the ring
                th, r = self.rng.uniform(0, 2 * np.pi, m), self.rng.uniform(ring[2], ring[3], m)
                c = np.column_stack([ring[0] + r * np.cos(th), ring[1] + r * np.sin(th)])
                h = th + np.pi / 2
            ok = ~self.inside_building(c)
            xy, head = np.concatenate([xy, c[ok]]), np.concatenate([head, h[ok]])
        for car, (x, y), hd in zip(self.cars, xy, head):
            if self.rng.random() < self.cfg['p_car']:
                car.position = p3([x, y, self.ground_z + self.car_half_h])
                car.orientation = p3([hd, 0.0, 0.0])
            else:
                car.position = p3([x, y, -100.0])

    def true_positions(self, x):
        xmin, xmax, ymin, ymax = self.region
        j = self.cfg['jitter']
        z = np.column_stack([x + self.rng.normal(0, self.cfg['gps_sigma'], x.shape),
                             np.full(len(x), self.cfg['ue_height'])])
        z += self.rng.uniform(-j, j, z.shape)
        z[:, 0] = np.clip(z[:, 0], xmin, xmax)
        z[:, 1] = np.clip(z[:, 1], ymin, ymax)
        return z

    # ---- receivers and solve
    def set_receivers(self, z):
        if len(z) != self.n_rx:
            for i in range(self.n_rx):
                self.scene.remove(f'rx{i}')
            for i in range(len(z)):
                self.scene.add(Receiver(name=f'rx{i}', position=z[i].tolist()))
            self.n_rx = len(z)
        else:
            for i in range(len(z)):
                self.scene.receivers[f'rx{i}'].position = p3(z[i])

    def path_coeffs(self, z, seed):
        """a (n_rx, N, P): coefficient of every path at every BS antenna (narrowband), per receiver;
        h = a.sum(-1). Used by the bank mode, which adds a random phase per path (fading)."""
        self.set_receivers(z)
        c = self.cfg
        paths = self.solver(self.scene, max_depth=c['max_depth'], los=True, specular_reflection=True,
                            diffuse_reflection=False, refraction=False, synthetic_array=True,
                            samples_per_src=c['samples_per_src'], seed=int(seed))
        a, _ = paths.cir(out_type='numpy')
        if isinstance(a, tuple):                     # (real, imag)
            a = a[0] + 1j * a[1]
        a = np.asarray(a)                            # [rx, rx_ant, tx, tx_ant, paths, time]
        if a.shape[4] == 0:
            return np.zeros((len(z), c['n_ant'], 1), np.complex64)
        return a[:, 0, 0, :, :, 0].astype(np.complex64)

    def channels(self, z, seed, los_only=False):
        """h (n_rx, N): narrowband downlink channel of every receiver."""
        self.set_receivers(z)
        c = self.cfg
        kw = dict(max_depth=0 if los_only else c['max_depth'], los=True,
                  specular_reflection=not los_only, diffuse_reflection=False,
                  refraction=False, synthetic_array=True,
                  samples_per_src=c['samples_per_src'], seed=int(seed))
        paths = self.solver(self.scene, **kw)
        a, _ = paths.cir(out_type='numpy')
        if isinstance(a, tuple):                     # (real, imag)
            a = a[0] + 1j * a[1]
        a = np.asarray(a)                            # [rx, rx_ant, tx, tx_ant, paths, time]
        if a.shape[4] == 0:
            return np.zeros((len(z), c['n_ant']), complex)
        return a[:, 0, 0, :, :, 0].sum(-1)

    def beam_powers(self, h, noisy=True):
        """Received power of every beam (W), measured (noisy) or noiseless."""
        y = np.sqrt(self.Ptx) * h @ self.F
        if noisy:
            y = y + np.sqrt(self.N0 / 2) * (self.rng.standard_normal(y.shape)
                                            + 1j * self.rng.standard_normal(y.shape))
        return np.abs(y) ** 2


# ------------------------------------------------------------------ phases
CKPT_EVERY = 300          # seconds between checkpoints (a Colab session can stop at any time)


def _load_ckpt(out, name):
    """Partial results of an interrupted phase, or None."""
    f = os.path.join(out, f'{name}_partial.npz')
    if not os.path.exists(f):
        return None
    d = dict(np.load(f))
    print(f'  resuming {name} from {f}: {int(d["done"])} done', flush=True)
    return d


def _save_ckpt(out, name, **arrs):
    f = os.path.join(out, f'{name}_partial.npz')
    np.savez(f + '.tmp.npz', **arrs)                  # write, then rename: never a half file
    os.replace(f + '.tmp.npz', f)


def _reseed(W, name, done):
    # a resumed run continues with a fresh stream (not a replay of the first draws)
    W.rng = np.random.default_rng([W.cfg['seed'], done, len(name)])


def run_pool(W, out):
    c = W.cfg
    b = c['pool_batch']
    ck = _load_ckpt(out, 'pool')
    if ck is None:
        x = W.sample_x(c['n_pool'])
        z = np.zeros((len(x), 3))
        best = np.zeros(len(x), np.int16)
        pow_db = np.zeros((len(x), c['n_beams']), np.float32)
        layout = np.zeros(len(x), np.int32)
        start = 0
    else:
        x, z, best, pow_db, layout = (ck[k] for k in ('x', 'z', 'best', 'pow_db', 'layout'))
        start = int(ck['done'])
        _reseed(W, 'pool', start)
    t0, t_ck = time.time(), time.time()
    for li, i in enumerate(range(0, len(x), b)):
        if i < start:
            continue
        j = slice(i, i + b)
        W.draw_cars()
        z[j] = W.true_positions(x[j])
        P = W.beam_powers(W.channels(z[j], seed=10_000_000 + li))
        best[j] = P.argmax(1)
        pow_db[j] = 10 * np.log10(P) + 30            # dBm
        layout[j] = li
        done = min(i + b, len(x))
        if li % max(1, 500 // b) == 0:
            el = time.time() - t0
            print(f'  pool {done}/{len(x)}  {el:.0f}s  eta {el / (done - start) * (len(x) - done):.0f}s',
                  flush=True)
        if time.time() - t_ck > CKPT_EVERY:
            _save_ckpt(out, 'pool', x=x, z=z, best=best, pow_db=pow_db, layout=layout, done=done)
            t_ck = time.time()
    np.savez_compressed(os.path.join(out, 'pool.npz'), x=x, z=z, best=best, pow_db=pow_db,
                        layout=layout, region=W.region, bs=W.bs)
    if os.path.exists(os.path.join(out, 'pool_partial.npz')):
        os.remove(os.path.join(out, 'pool_partial.npz'))
    print(f'pool: {len(x)} points, beam histogram (top 10):',
          np.argsort(-np.bincount(best, minlength=c['n_beams']))[:10])


def run_eval(W, out, x, R, name, extra=None):
    c = W.cfg
    ck = _load_ckpt(out, name)
    if ck is None:
        best = np.zeros((len(x), R), np.int16)
        pow_sum = np.zeros((len(x), c['n_beams']))
        start = 0
    else:
        x, best, pow_sum = ck['x'], ck['best'], ck['pow_sum']   # the points of the first run
        start = int(ck['done'])
        _reseed(W, name, start)
    t0, t_ck = time.time(), time.time()
    for r in range(start, R):
        W.draw_cars()
        h = W.channels(W.true_positions(x), seed=20_000_000 * (1 + (name == 'eval_grid')) + r)
        best[:, r] = W.beam_powers(h).argmax(1)
        pow_sum += W.beam_powers(h, noisy=False)
        if r % 10 == 0:
            el = time.time() - t0
            print(f'  {name} draw {r + 1}/{R}  {el:.0f}s  eta {el / (r + 1 - start) * (R - r - 1):.0f}s',
                  flush=True)
        if time.time() - t_ck > CKPT_EVERY:
            _save_ckpt(out, name, x=x, best=best, pow_sum=pow_sum, done=r + 1)
            t_ck = time.time()
    np.savez_compressed(os.path.join(out, f'{name}.npz'), x=x, best=best, mean_pow=pow_sum / R,
                        region=W.region, bs=W.bs, **(extra or {}))
    if os.path.exists(os.path.join(out, f'{name}_partial.npz')):
        os.remove(os.path.join(out, f'{name}_partial.npz'))
    print(f'{name}: {len(x)} points x {R} draws saved')


# ------------------------------------------------------------------ bank mode
def _nearest(pts, q, chunk=256):
    """Index of the nearest row of pts (n, 2) for every row of q (m, 2) (used once per grid cell)."""
    try:
        from scipy.spatial import cKDTree
        return cKDTree(pts).query(q)[1]
    except ImportError:                                  # chunked brute force
        out = np.empty(len(q), np.int64)
        for s in range(0, len(q), chunk):
            d = ((q[s:s + chunk, None, :] - pts[None]) ** 2).sum(-1)
            out[s:s + chunk] = d.argmin(1)
        return out


def _savez_atomic(path, **arrs):
    np.savez_compressed(path + '.tmp.npz', **arrs)       # write, then rename: never a half file
    os.replace(path + '.tmp.npz', path)


def _bank_setup(W, out):
    """Receiver grid, points and the (layout, receiver) of every draw: drawn once (seed), saved in
    bank_setup.npz and reused by every shard and every resumed run."""
    c = W.cfg
    setup_f = os.path.join(out, 'bank_setup.npz')
    if os.path.exists(setup_f):
        return dict(np.load(setup_f))
    xmin, xmax, ymin, ymax = W.region
    s, L = c['rx_step'], c['n_layouts']
    xs, ys = np.arange(xmin + s / 2, xmax, s), np.arange(ymin + s / 2, ymax, s)
    gx, gy = np.meshgrid(xs, ys)
    cells = np.column_stack([gx.ravel(), gy.ravel()])
    free = ~W.inside_building(cells)
    rx = cells[free]                                     # the receivers: free cells of the grid
    cell2rx = np.full(len(cells), -1, np.int64)          # every cell -> its nearest receiver
    cell2rx[free] = np.arange(free.sum())
    cell2rx[~free] = _nearest(rx, cells[~free])

    def to_rx(q):                                        # nearest receiver of points q (m, 2)
        ix = np.clip(np.floor((q[:, 0] - xmin) / s).astype(np.int64), 0, len(xs) - 1)
        iy = np.clip(np.floor((q[:, 1] - ymin) / s).astype(np.int64), 0, len(ys) - 1)
        return cell2rx[iy * len(xs) + ix]

    g, shape = grid_points(W)
    d = W.density(g)
    S = dict(rx=rx, x_pool=W.sample_x(c['n_pool']), x_ev=W.sample_x(c['n_eval']),
             x_gr=g, density=d / d.sum(), grid_shape=np.array(shape),
             region=np.array(W.region, float), bs=np.array(W.bs, float), n_layouts=np.array(L))
    draw = lambda x, R: (W.rng.integers(0, L, (len(x), R)).astype(np.int16),
                         to_rx((x[:, None, :] + W.rng.normal(0, c['gps_sigma'], (len(x), R, 2))
                                ).reshape(-1, 2)).reshape(len(x), R).astype(np.int32))
    S['lay_pool'], S['rx_pool'] = draw(S['x_pool'], 1)
    S['lay_ev'], S['rx_ev'] = draw(S['x_ev'], c['R_eval'])
    S['lay_gr'], S['rx_gr'] = draw(S['x_gr'], c['R_grid'])
    S['lay_gr'][S['density'] <= 0] = -1                  # grid points inside buildings: no draws
    _savez_atomic(setup_f, **S)                          # identical in every shard (same seed)
    return S


def _bank_sets(S):
    return {'pool': (S['lay_pool'], S['rx_pool'], 'best_pool', 'pow_pool'),
            'eval_px': (S['lay_ev'], S['rx_ev'], 'best_ev', 'sum_ev'),
            'eval_grid': (S['lay_gr'], S['rx_gr'], 'best_gr', 'sum_gr')}


def _bank_write(out, S, acc, c):
    zp = np.column_stack([S['rx'][S['rx_pool'][:, 0]], np.full(len(S['x_pool']), c['ue_height'])])
    reg, bs = tuple(S['region']), S['bs']
    _savez_atomic(os.path.join(out, 'pool.npz'), x=S['x_pool'], z=zp, best=acc['best_pool'],
                  pow_db=acc['pow_pool'], layout=S['lay_pool'][:, 0].astype(np.int32), region=reg, bs=bs)
    _savez_atomic(os.path.join(out, 'eval_px.npz'), x=S['x_ev'], best=acc['best_ev'],
                  mean_pow=acc['sum_ev'] / S['lay_ev'].shape[1], region=reg, bs=bs)
    n_gr = np.maximum((S['lay_gr'] >= 0).sum(1), 1)[:, None]
    _savez_atomic(os.path.join(out, 'eval_grid.npz'), x=S['x_gr'], best=acc['best_gr'],
                  mean_pow=acc['sum_gr'] / n_gr, region=reg, bs=bs,
                  density=S['density'], grid_shape=S['grid_shape'])
    print(f'bank: pool.npz, eval_px.npz, eval_grid.npz saved in {out}', flush=True)


def merge_bank(out, c):
    """Combine the n_shards shard files (shard k owns the layouts l = k mod n_shards)."""
    S = dict(np.load(os.path.join(out, 'bank_setup.npz')))
    K = c['n_shards']
    files = [os.path.join(out, f'bank_shard{k}of{K}.npz') for k in range(K)]
    missing = [f for f in files if not os.path.exists(f)]
    if missing:
        print(f'bank merge: {len(missing)} of {K} shards not finished yet')
        return False
    acc = None
    for k, f in enumerate(files):
        sh = dict(np.load(f))
        if acc is None:
            acc = {key: np.zeros_like(v) for key, v in sh.items() if key != 'done'}
        for lay, _, kb, ks in _bank_sets(S).values():
            own = (lay >= 0) & (lay % K == k)            # (point, draw) pairs of this shard
            if kb == 'best_pool':
                acc[kb][own[:, 0]] = sh[kb][own[:, 0]]
                acc[ks][own[:, 0]] = sh[ks][own[:, 0]]
            else:
                acc[kb][own] = sh[kb][own]
                acc[ks] += sh[ks]                        # noiseless power sums over disjoint draws
    _bank_write(out, S, acc, c)
    return True


def run_bank(W, out):
    """pool.npz, eval_px.npz, eval_grid.npz from n_layouts solves in total.

    The ray tracing depends on the car layout only, so each of L = n_layouts random layouts is
    traced once, with receivers on a fixed grid of the free area (step rx_step), and every draw
    reuses it:
        layout   uniform among the L, independently for every pool point and every eval draw;
        GPS      true position = the grid receiver nearest to x + N(0, gps_sigma^2 I);
        fading   an independent uniform phase on every path (replaces the cm jitter, which
                 needs a new solve);
        noise    thermal noise on the measured beam powers, as in the per-draw mode.
    Given the bank, pool points are i.i.d. and the eval draws follow the same model, so the true
    p(x) is consistent with the data.

    Shards (n_shards > 1, e.g. a Slurm job array): shard k traces the layouts l = k mod n_shards and
    saves bank_shard<k>of<K>.npz; the last shard to finish (or --phases bank_merge) writes the three
    files. Every layout uses its own random stream, so the result does not depend on n_shards.
    Each shard resumes from its own checkpoint."""
    c = W.cfg
    L, K, k = c['n_layouts'], c['n_shards'], c['shard']
    S = _bank_setup(W, out)
    rx = S['rx']
    mine = list(range(k, L, K))
    tag = 'bank' if K == 1 else f'bank_shard{k}of{K}'
    print(f'bank: {L} layouts x {len(rx)} receivers (step {c["rx_step"]} m), '
          f'{-(-len(rx) // c["rx_chunk"])} solves per layout; this job: {len(mine)} layouts '
          f'(shard {k} of {K}); pool {len(S["x_pool"])}, eval_px {S["lay_ev"].shape}, '
          f'eval_grid {S["lay_gr"].shape}', flush=True)
    if K > 1 and os.path.exists(os.path.join(out, tag + '.npz')):
        print(f'{tag}.npz exists: shard done')
        merge_bank(out, c)
        return
    ck = _load_ckpt(out, tag)
    if ck is None:
        acc = {'best_pool': np.zeros(len(S['x_pool']), np.int16),
               'pow_pool': np.zeros((len(S['x_pool']), c['n_beams']), np.float32),
               'best_ev': np.zeros(S['lay_ev'].shape, np.int16),
               'sum_ev': np.zeros((len(S['x_ev']), c['n_beams'])),
               'best_gr': np.zeros(S['lay_gr'].shape, np.int16),
               'sum_gr': np.zeros((len(S['x_gr']), c['n_beams']))}
        start = 0
    else:
        acc = {key: v for key, v in ck.items() if key != 'done'}
        start = int(ck['done'])
    t0, t_ck = time.time(), time.time()
    z = np.column_stack([rx, np.full(len(rx), c['ue_height'])])
    for n_done, l in enumerate(mine[start:], start + 1):
        W.rng = np.random.default_rng([c['seed'], 99, l])     # per layout: reproducible, resumable
        W.draw_cars()
        A = [W.path_coeffs(z[s:s + c['rx_chunk']], seed=30_000_000 + 1000 * l + s // c['rx_chunk'])
             for s in range(0, len(rx), c['rx_chunk'])]
        P = max(a.shape[2] for a in A)
        A = np.concatenate([np.pad(a, ((0, 0), (0, 0), (0, P - a.shape[2]))) for a in A])   # (n_rx, N, P)
        for name, (lay, rxi, kb, ks) in _bank_sets(S).items():
            ii, rr = np.nonzero(lay == l)                     # the (point, draw) pairs of this layout
            for s in range(0, len(ii), c['pair_chunk']):
                i, r = ii[s:s + c['pair_chunk']], rr[s:s + c['pair_chunk']]
                ph = np.exp(2j * np.pi * W.rng.random((len(i), P))).astype(np.complex64)
                h = np.einsum('nkp,np->nk', A[rxi[i, r]], ph)
                Pm = W.beam_powers(h)
                if name == 'pool':
                    acc[kb][i] = Pm.argmax(1)
                    acc[ks][i] = 10 * np.log10(Pm + 1e-30) + 30          # dBm
                else:
                    acc[kb][i, r] = Pm.argmax(1)
                    np.add.at(acc[ks], i, W.beam_powers(h, noisy=False))
        el = time.time() - t0
        print(f'  layout {l} ({n_done}/{len(mine)} of this job)  {P} paths max  {el:.0f}s  '
              f'eta {el / (n_done - start) * (len(mine) - n_done):.0f}s', flush=True)
        if time.time() - t_ck > CKPT_EVERY or n_done == len(mine):
            _save_ckpt(out, tag, done=n_done, **acc)
            t_ck = time.time()
    part = os.path.join(out, f'{tag}_partial.npz')
    if K == 1:
        _bank_write(out, S, acc, c)
        if os.path.exists(part):
            os.remove(part)
    else:
        if os.path.exists(part):
            os.replace(part, os.path.join(out, tag + '.npz'))
        else:                                            # no layout in this shard
            _savez_atomic(os.path.join(out, tag + '.npz'), done=0, **acc)
        print(f'{tag}.npz saved ({time.time() - t0:.0f}s)')
        merge_bank(out, c)


def grid_points(W):
    xmin, xmax, ymin, ymax = W.region
    s = W.cfg['grid_step']
    gx, gy = np.meshgrid(np.arange(xmin + s / 2, xmax, s), np.arange(ymin + s / 2, ymax, s))
    return np.column_stack([gx.ravel(), gy.ravel()]), gx.shape


def inspect(W, out):
    lines = [f'mitsuba variant: {mi.variant()}', f'scene: {W.cfg["scene"]}',
             'objects (bounding boxes x / y / z, m):'] + \
            [f'  {n}: x [{lo[0]:.1f}, {hi[0]:.1f}]  y [{lo[1]:.1f}, {hi[1]:.1f}]  '
             f'z [{lo[2]:.1f}, {hi[2]:.1f}]' + ('   <- building' if n in W.build else '')
             for n, (lo, hi) in sorted(W.bb.items())] + [
             f'buildings: {len(W.build)} (tallest {W.roof_top:.1f} m); ground at z = {W.ground_z:.2f}',
             f'added cars: {len(W.cars)} (low_poly_car, metal, present w.p. {W.cfg["p_car"]})',
             f'region [xmin, xmax, ymin, ymax] = {np.round(W.region, 2).tolist()}',
             f'BS position = {np.round(W.bs, 2).tolist()}']
    x = W.sample_x(300)
    z = W.true_positions(x)
    W.draw_cars()                                 # one random car layout for this check
    car_xy = np.array([to_np3(c.position)[:2] for c in W.cars
                       if to_np3(c.position)[2] > -50]).reshape(-1, 2)
    h_los = W.channels(z, seed=1, los_only=True)
    h = W.channels(z, seed=1)
    P = W.beam_powers(h, noisy=False)
    snr = 10 * np.log10(P.max(1) / W.N0 + 1e-30)
    lines += [f'LOS fraction (one car layout, {len(car_xy)} cars present, 300 points from P_X): '
              f'{np.mean(np.abs(h_los).sum(1) > 0):.2f}   (0 => BS inside a building)',
              f'points with no path at all: {np.mean(np.abs(h).sum(1) == 0):.2f}',
              f'best-beam SNR [dB]: median {np.median(snr):.1f}, 5% {np.percentile(snr, 5):.1f}, '
              f'95% {np.percentile(snr, 95):.1f}',
              f'distinct best beams: {len(np.unique(P.argmax(1)))} of {W.cfg["n_beams"]}']
    print('\n'.join(lines))
    with open(os.path.join(out, 'inspect.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        xmin, xmax, ymin, ymax = W.region
        # top view: height map by ray casting (exact also for merged meshes; the Mitsuba
        # renderer crashes on Explorer). Saved too, to choose region / BS / clusters.
        step = max(0.5, max(xmax - xmin, ymax - ymin) / 800)
        gx, gy, hmap = W.height_map(step)
        np.savez_compressed(os.path.join(out, 'height_map.npz'), x=gx, y=gy, z=hmap, step=step)
        fig, ax = plt.subplots(figsize=(12, 10))
        im = ax.imshow(np.where(hmap > 3.0, hmap, np.nan), origin='lower', cmap='Greys',
                       extent=(gx[0], gx[-1] + step, gy[0], gy[-1] + step), vmin=0, alpha=0.8)
        fig.colorbar(im, ax=ax, shrink=0.6, label='building height (m)')
        ax.scatter(*x.T, s=6, c=P.argmax(1), cmap='turbo', vmin=0, vmax=W.cfg['n_beams'] - 1,
                   zorder=3)
        ax.plot(*car_xy.T, 's', color='tab:orange', ms=7, label='cars (one layout)', zorder=3)
        ax.plot(*W.bs[:2], 'k^', ms=10, label='BS', zorder=4)
        ax.add_patch(plt.Rectangle((xmin, ymin), xmax - xmin, ymax - ymin, fill=False, ls='--',
                                   label='UE region'))
        ax.autoscale()
        ax.set_aspect('equal')
        ax.legend()
        ax.set_title('buildings (grey), cars (orange), UE positions from P_X coloured by best beam')
        fig.savefig(os.path.join(out, 'inspect.png'), dpi=120, bbox_inches='tight')
    except Exception as e:                          # plots are optional
        print('plot/render skipped:', e)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--phases', default='pool,eval_px,eval_grid')
    ap.add_argument('--inspect', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--cpu', action='store_true', help='ray tracing on the CPU (LLVM)')
    ap.add_argument('--set', nargs='*', default=[], help='overrides, e.g. n_pool=5000 gps_sigma=2')
    args = ap.parse_args()

    cfg = dict(CFG)
    if args.smoke:
        cfg.update(SMOKE)
    for kv in args.set:
        k, v = kv.split('=', 1)
        cfg[k] = json.loads(v)
    os.makedirs(args.out, exist_ok=True)
    W = World(cfg)
    print(f'mitsuba variant: {mi.variant()} | region {np.round(W.region, 2).tolist()} | '
          f'BS {np.round(W.bs, 2).tolist()} | cars {len(W.cars)}')
    with open(os.path.join(args.out, f'config_{args.phases.replace(",", "_")}.json'
                           if not args.inspect else 'config.json'), 'w') as f:
        json.dump({**cfg, 'region_used': list(W.region), 'bs_used': W.bs.tolist(),
                   'noise_W': W.N0}, f, indent=2)
    if args.inspect:
        inspect(W, args.out)
        return
    phases = args.phases.split(',')
    if 'bank_merge' in phases:
        merge_bank(args.out, cfg)
        return
    if 'bank' in phases:
        run_bank(W, args.out)
        return
    if 'pool' in phases:
        run_pool(W, args.out)
    if 'eval_px' in phases:
        run_eval(W, args.out, W.sample_x(cfg['n_eval']), cfg['R_eval'], 'eval_px')
    if 'eval_grid' in phases:
        g, shape = grid_points(W)
        d = W.density(g)
        run_eval(W, args.out, g, cfg['R_grid'], 'eval_grid',
                 extra=dict(density=d / d.sum(), grid_shape=np.array(shape)))


if __name__ == '__main__':
    main()
