"""Turn the checkpoints of an unfinished run (<phase>_partial.npz) into pool.npz, eval_px.npz,
eval_grid.npz, so run_reliability.py can be run on the samples/draws done so far.

    python partial_to_final.py <in_folder> <out_folder> [--pool FILE] [--eval_px FILE] [--eval_grid FILE]

- pool: the first `done` points.  eval_*: the first `done` draws (mean_pow = pow_sum / done).
- region: from config_*.json (region_used) if present in <in_folder>, else from the grid
  (centres are at xmin + step/2, ...).  density on the grid: the cluster mixture of the config
  (CFG defaults unless config_*.json says otherwise), 0 where the channel was 0 in every draw
  (inside buildings), which is what make_sionna_dataset.py does with its ray-cast test.
"""
import argparse
import glob
import json
import os

import numpy as np

DEFAULT = dict(clusters=[(0.20, 0.50, 3.0, 0.35), (0.55, 0.30, 2.0, 0.25), (0.82, 0.70, 4.0, 0.15)],
               background=0.25, grid_step=0.5)

ap = argparse.ArgumentParser()
ap.add_argument('inp')
ap.add_argument('out')
for ph in ['pool', 'eval_px', 'eval_grid']:
    ap.add_argument(f'--{ph}', default=None, help=f'file name in <inp> (default {ph}_partial.npz)')
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

cfg = dict(DEFAULT)
cfgs = sorted(glob.glob(os.path.join(a.inp, 'config*.json')))
if cfgs:
    with open(cfgs[0]) as f:
        cfg.update(json.load(f))
    print('config from', cfgs[0])


def ld(ph):
    return dict(np.load(os.path.join(a.inp, getattr(a, ph) or f'{ph}_partial.npz')))


g = ld('eval_grid')
gx, gy = np.unique(g['x'][:, 0]), np.unique(g['x'][:, 1])
s = float(cfg['grid_step'])
if 'region_used' in cfg:
    region = np.array(cfg['region_used'], float)
else:
    region = np.array([gx.min() - s / 2, gx.max() + s / 2, gy.min() - s / 2, gy.max() + s / 2])
xmin, xmax, ymin, ymax = region
bs = np.array(cfg.get('bs_used', [np.nan] * 3), float)

# pool
p = ld('pool')
n = int(p['done'])
np.savez_compressed(os.path.join(a.out, 'pool.npz'), x=p['x'][:n], z=p['z'][:n], best=p['best'][:n],
                    pow_db=p['pow_db'][:n], layout=p['layout'][:n], region=region, bs=bs)
print(f'pool: {n} / {len(p["x"])} points')

# eval_px
e = ld('eval_px')
r = int(e['done'])
np.savez_compressed(os.path.join(a.out, 'eval_px.npz'), x=e['x'], best=e['best'][:, :r],
                    mean_pow=e['pow_sum'] / r, region=region, bs=bs)
print(f'eval_px: {len(e["x"])} points x {r} / {e["best"].shape[1]} draws')

# eval_grid
r = int(g['done'])
xy = g['x']
d = np.full(len(xy), cfg['background'] / ((xmax - xmin) * (ymax - ymin)))
for u, v, sd, w in cfg['clusters']:
    cx, cy = xmin + u * (xmax - xmin), ymin + v * (ymax - ymin)
    d += w * np.exp(-((xy[:, 0] - cx) ** 2 + (xy[:, 1] - cy) ** 2) / (2 * sd ** 2)) / (2 * np.pi * sd ** 2)
d = np.where(g['pow_sum'].max(1) > 0, d, 0.0)
np.savez_compressed(os.path.join(a.out, 'eval_grid.npz'), x=xy, best=g['best'][:, :r],
                    mean_pow=g['pow_sum'] / r, region=region, bs=bs, density=d / d.sum(),
                    grid_shape=np.array([len(gy), len(gx)]))
print(f'eval_grid: {len(xy)} points x {r} / {g["best"].shape[1]} draws, grid {len(gy)} x {len(gx)}, '
      f'{np.mean(d == 0):.0%} blanked (zero channel)')
