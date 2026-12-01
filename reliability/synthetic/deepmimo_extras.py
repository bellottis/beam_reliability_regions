"""Extras for an existing make_deepmimo_dataset.py run (no new draws, the dataset is unchanged):

    extras.npz  in the run folder:
        pool_los_x, eval_los_x, grid_los_x   LoS status of the ray-traced user nearest to the reported x
        pool_los_z                           LoS status of the true user of each pool sample (its one draw)
        pool_los_frac, eval_los_frac, grid_los_frac
                                             P(true user is LoS | x) under the GPS error (Monte Carlo)
        bld_xy, bld_ptr                      building roof polygons: polygon i is bld_xy[bld_ptr[i]:bld_ptr[i+1]]
    extras.txt  the checks below

Checks:
    world      the World rebuilt from config.json reproduces the run (region, BS, ULA axis, noise level);
    array      the beam powers of our ULA model, against DeepMIMO's own channels (dm.compute_channels,
               16 x 1 array, rotation searched) combined with the same codebook: share of users with the
               same deterministic best beam;
    codebook   our DFT beams against DeepMIMO's steering vectors (dm.steering_vec) at the same angles.

Run (needs `pip install deepmimo`; the scenario is downloaded to ./deepmimo_scenarios, ~30 MB):
    python deepmimo_extras.py --run ~/Downloads/dm_run
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_deepmimo_dataset import World  # noqa: E402


def los_frac(W, x, draws, rng, chunk=20000):
    """Share of GPS draws whose true (nearest) user is LoS."""
    out = np.zeros(len(x))
    los = W.is_los[:, 0]
    for s in range(0, len(x), chunk):
        xs = x[s:s + chunk]
        acc = np.zeros(len(xs))
        for _ in range(draws):
            acc += los[W.tree.query(xs + rng.normal(0, W.cfg['gps_sigma'], xs.shape))[1]]
        out[s:s + chunk] = acc / draws
    return out


def buildings(ds):
    """Roof polygons (faces with an upward normal) of the building objects, in the x-y plane."""
    objs = list(ds.scene.objects)
    labels = {o.label for o in objs}
    # campus scenarios label them 'buildings'; otherwise (e.g. converted Sionna scenes) take all but the ground
    keep = (lambda o: o.label == 'buildings') if 'buildings' in labels else \
        (lambda o: o.label not in ('terrain', 'ground', 'floor'))
    polys = []
    for o in filter(keep, objs):
        for f in o.faces:
            v = np.asarray(f.vertices, float)
            if v.ndim != 2 or len(v) < 3:                 # degenerate face (Sionna conversion)
                continue
            n = np.zeros(3)                               # Newell normal, robust for any polygon
            for a, b in zip(v, np.roll(v, -1, 0)):
                n += [(a[1] - b[1]) * (a[2] + b[2]), (a[2] - b[2]) * (a[0] + b[0]), (a[0] - b[0]) * (a[1] + b[1])]
            if np.linalg.norm(n) > 0 and abs(n[2]) / np.linalg.norm(n) > 0.9 and v[:, 2].mean() > 0.5:
                polys.append(v[:, :2])                    # horizontal face above the ground: a roof
    print(f'buildings: {len(polys)} roof polygons from labels {sorted(labels)}')
    if not polys:
        return np.zeros((0, 2)), np.zeros(1, int)
    ptr = np.cumsum([0] + [len(p) for p in polys])
    return np.concatenate(polys), ptr


def array_check(W, dm, ds, n_users, rng, lines):
    """DeepMIMO channels (16 x 1 ULA, rotation searched) + our codebook vs our ULA model."""
    import itertools
    # users of the dataset that have paths, matched to W.z (same order: W keeps the users with paths)
    g = lambda k: np.asarray(ds[k], float)
    ok = (~np.isnan(g('power')) & ~np.isnan(g('aod_az')) & ~np.isnan(g('aod_el'))).any(1)   # as in World
    idx_ok = np.flatnonzero(ok)
    pick = np.sort(rng.choice(len(idx_ok), n_users, replace=False))
    sub = ds.trim(idxs=idx_ok[pick])
    P_ours = W.beams(pick, stochastic=False)[1]
    best_ours = P_ours.argmax(1)
    beta = np.rad2deg(np.arctan2(W.ula_axis[1], W.ula_axis[0]))
    res = []

    def dm_powers(gamma, conj, flip):
        p = dm.ChannelParameters()
        p.bs_antenna.shape = np.array([W.cfg['n_ant'], 1])
        p.bs_antenna.rotation = np.array([0, 0, gamma])
        p.num_paths = W.cfg['max_paths']
        sub.compute_channels(p)
        h = np.asarray(sub.channel)[:, 0, :, 0]                       # (users, N): one rx antenna, carrier
        Pd = np.abs((h.conj() if conj else h) @ W.F.conj()) ** 2
        return Pd[:, ::-1] if flip else Pd

    def agree(gamma):
        return {key: float(np.mean(dm_powers(gamma, *key).argmax(1) == best_ours))
                for key in itertools.product([False, True], [False, True])}

    for g in np.arange(0, 360, 15):
        for key, a in agree(g).items():
            res.append((a, g, key))
    a, g0, key = max(res)
    for g in np.arange(g0 - 14, g0 + 15, 1):
        res.append((agree(g)[key], g, key))
    a, g, key = max(res)
    Pd = dm_powers(g, *key)
    bd = Pd.argmax(1)
    diff = bd != best_ours
    loss = 10 * np.log10(P_ours.max(1) / P_ours[np.arange(len(bd)), bd])
    corr = np.mean([np.corrcoef(P_ours[i], Pd[i])[0, 1] for i in range(len(bd))])
    lines.append(f'array: DeepMIMO channels on {n_users} users, best rotation {g:.0f} deg about z '
                 f'(our ULA axis at azimuth {beta:.1f} deg), conj={key[0]}, mirrored beam index={key[1]}: '
                 f'same deterministic best beam for {100 * a:.1f}% of the users, within one beam for '
                 f'{100 * np.mean(np.abs(bd - best_ours) <= 1):.1f}%; where they differ, the DeepMIMO best beam is '
                 f'{np.median(loss[diff]):.2f} dB below ours (median, our model); mean correlation of the '
                 f'64 beam powers {corr:.4f}')
    return a


def codebook_check(W, dm, lines):
    N, M = W.cfg['n_ant'], W.cfg['n_beams']
    um = W.um                                       # beam directions of the codebook in use (shifted or 3GPP grid)
    best = 0.0
    for spec in ['acos', '90-acos']:
        ang = np.rad2deg(np.arccos(um)) if spec == 'acos' else 90 - np.rad2deg(np.arccos(um))
        S = np.array([np.asarray(dm.steering_vec(np.array([N, 1]), phi=a)).ravel() for a in ang]).T
        S = S / np.linalg.norm(S, axis=0, keepdims=True)
        for conj in [False, True]:
            SS = S.conj() if conj else S
            c = np.abs(np.sum(W.F.conj() * SS, 0))
            if c.min() > best:
                best, desc = c.min(), (spec, conj, c.mean())
    lines.append(f'codebook: |<our beam m, dm.steering_vec at the same angle>|, phi = {desc[0]}(u_m), conj={desc[1]}: '
                 f'min over the {M} beams {best:.4f}, mean {desc[2]:.4f} (1 = identical up to a phase)')
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True, help='folder of the make_deepmimo_dataset.py run')
    ap.add_argument('--los_draws', type=int, default=200)
    ap.add_argument('--check_users', type=int, default=4000)
    args = ap.parse_args()
    run = os.path.expanduser(args.run)
    cfg = json.load(open(os.path.join(run, 'config.json')))
    base = {k: v for k, v in cfg.items() if not k.endswith('_used') and k not in
            ('angle_convention', 'ula_axis', 'noise_rel', 'grid_spacing')}
    W = World(base)
    import deepmimo as dm
    ds = dm.load(cfg['scenario'], max_paths=cfg['max_paths'])
    if type(ds).__name__ == 'MacroDataset':
        ds = ds[cfg['bs_index']]
    lines = []

    same = (np.allclose(W.region, cfg['region_used']) and np.allclose(W.bs, cfg['bs_used'])
            and np.allclose(W.ula_axis, cfg['ula_axis']) and np.isclose(W.N0, cfg['noise_rel'], rtol=1e-4))
    lines.append(f'world: rebuilt World matches config.json (region, BS, ULA axis, noise): {same}')

    rng = np.random.default_rng(12345)
    array_check(W, dm, ds, args.check_users, rng, lines)
    codebook_check(W, dm, lines)

    pool = np.load(os.path.join(run, 'pool.npz'))
    ev = np.load(os.path.join(run, 'eval_px.npz'))
    gr = np.load(os.path.join(run, 'eval_grid.npz'))
    los = W.is_los[:, 0]
    near = lambda x: los[W.tree.query(x)[1]]
    out = dict(pool_los_x=near(pool['x']), eval_los_x=near(ev['x']), grid_los_x=near(gr['x']),
               pool_los_z=los[W.tree.query(pool['z'][:, :2])[1]])
    for name, x in [('pool', pool['x']), ('eval', ev['x']), ('grid', gr['x'])]:
        out[f'{name}_los_frac'] = los_frac(W, x, args.los_draws, rng)
    out['bld_xy'], out['bld_ptr'] = buildings(ds)
    np.savez_compressed(os.path.join(run, 'extras.npz'), **out)
    lines.append(f'LoS share (nearest user to x): pool {out["pool_los_x"].mean():.3f}, eval_px {out["eval_los_x"].mean():.3f}; '
                 f'{len(out["bld_ptr"]) - 1} roof polygons')
    print('\n'.join(lines))
    with open(os.path.join(run, 'extras.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
