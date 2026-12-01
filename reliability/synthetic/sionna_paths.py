"""Path-based version of sionna_powermaps.py: the coherent channel of one user per outdoor cell, for every layout of cars.

Instead of a radio map (power averaged over a cell, one solver call per beam), the path solver finds the rays that reach
each receiver, with their phases, and returns the channel h of the 16 BS antennas at that exact point. The beams are applied
afterwards (P_m = |f_m^H h|^2), so one call per layout gives all 64 beams, and the power includes the small-scale fading
(interference between the rays, which changes over a few centimetres).

Same scene, BS, array, codebook and layouts of cars as the power maps (the layouts are re-created from the same seed and the
same outdoor cells, read from the power-map file). Each cell has one receiver, at a uniform point of the cell drawn once and
kept in every layout: only the cars move, so every point is measured in every layout and its truth is exact. The cars are
those of the power maps; a receiver that falls inside a car in a layout is marked in covered (L, n_cells) and is not a valid
sample there (a user cannot stand inside a car).

    python sionna_paths.py rm_simple_street_canyon.npz [n_layouts]
Writes paths_<scene>.npz with the keys of the power-map file (P (L, M, n_cells), P_empty, cells, free, bs, cell) plus
rx_xy (L, n_cells, 2), the position of every receiver in every layout. Saves a checkpoint every 10 layouts and resumes.
"""
import os
import sys
import time

import drjit as dr
import mitsuba as mi
import numpy as np
import sionna.rt as rt
from sionna.rt import (ITURadioMaterial, PathSolver, PlanarArray, Receiver, SceneObject, Transmitter, load_scene)

src = sys.argv[1]
L = int(sys.argv[2]) if len(sys.argv) > 2 else 100
SCENE, NCARS, FREQ, N, M, UE_H = 'simple_street_canyon', 100, 3.5e9, 16, 64, 1.5
F = np.exp(2j * np.pi * np.outer(np.arange(N), np.arange(M)) / M) / np.sqrt(N)       # 3GPP / Sionna grid of beams
SAMPLES = int(float(os.environ.get('SAMPLES', '1e7')))   # rays shot per source: fewer leave receivers without a path
# to split the work over several GPUs: L0 <= l < L1 only (the random draws of the earlier layouts are still made, so the
# layouts are the same as in one run), written to OUT; merge the pieces with merge_paths.py
L0, L1 = int(os.environ.get('L0', 0)), int(os.environ.get('L1', L))
out = os.environ.get('OUT', f'paths_{SCENE}.npz')

d = np.load(src)
cells, free, bs, cell = d['cells'], d['free'], d['bs'], float(d['cell'])
free_xy = cells[free, :2]
C = len(free_xy)

sc = load_scene(getattr(rt.scene, SCENE))
sc.frequency = FREQ
el = dict(vertical_spacing=0.5, horizontal_spacing=0.5, pattern='iso', polarization='V')
sc.tx_array = PlanarArray(num_rows=1, num_cols=N, **el)
sc.rx_array = PlanarArray(num_rows=1, num_cols=1, **el)
sc.add(Transmitter(name='bs', position=mi.Point3f(*map(float, bs)), orientation=mi.Point3f(0.0, 0.0, 0.0)))
mat = ITURadioMaterial('car-metal', 'metal', thickness=0.01)
cars = [SceneObject(fname=rt.scene.low_poly_car, name=f'car{i}', radio_material=mat) for i in range(NCARS)]
sc.edit(add=cars)
rxs = []
for i, (x, y) in enumerate(free_xy):
    r = Receiver(name=f'u{i}', position=mi.Point3f(float(x), float(y), UE_H))
    sc.add(r)
    rxs.append(r)
solver = PathSolver()
print(f'{SCENE}: {C} receivers (one per outdoor cell), {NCARS} cars', flush=True)


def channels():
    paths = solver(sc, max_depth=5, los=True, specular_reflection=True, diffuse_reflection=False, refraction=False,
                   diffraction=True, edge_diffraction=True, synthetic_array=True, seed=42,
                   samples_per_src=SAMPLES, max_num_paths_per_src=SAMPLES)
    h = paths.cfr(frequencies=mi.Float([0.0]), normalize_delays=False, out_type='numpy')    # sum of the path coefficients
    return np.asarray(h).reshape(C, N)


def beam_powers(H):
    return (np.abs(H @ F.conj()) ** 2).T.astype(np.float32)                                # (M, C)


def inside_cars(xy, cars_xy, cars_yaw, margin=0.3):
    # True where a point is inside the footprint (4.4 x 1.8 m) of a car, with a margin
    dx = xy[:, None, 0] - cars_xy[None, :, 0]
    dy = xy[:, None, 1] - cars_xy[None, :, 1]
    c, s = np.cos(cars_yaw)[None], np.sin(cars_yaw)[None]
    u, v = c * dx + s * dy, -s * dx + c * dy
    return ((np.abs(u) < 2.2 + margin) & (np.abs(v) < 0.9 + margin)).any(1)


# the receivers: one fixed point per cell, drawn once and kept in every layout (only the cars move), so that the truth at
# each point is exact (every point is measured in every layout)
rng_rx = np.random.default_rng(123)
xy0 = free_xy + rng_rx.uniform(-cell / 2, cell / 2, (C, 2))
for r, p in zip(rxs, xy0):
    r.position = mi.Point3f(float(p[0]), float(p[1]), UE_H)

# empty scene: cars hidden
for c_ in cars:
    c_.position = mi.Point3f(0.0, 0.0, -100.0)
t0 = time.time()
P_empty_free = beam_powers(channels())
print(f'empty scene: {time.time() - t0:.0f} s; receivers with paths {np.mean(P_empty_free.max(0) > 0):.3f}', flush=True)

# the layouts of the power maps: the same random generator, the same draws, in the same order
rng = np.random.default_rng(0)
P = np.zeros((L, M, cells.shape[0]), np.float32)
rx_xy = np.zeros((L, cells.shape[0], 2), np.float32)
covered = np.zeros((L, cells.shape[0]), bool)            # receiver inside a car in that layout: not a valid sample
start = 0
if os.path.exists(out + '.part.npz'):
    ck = np.load(out + '.part.npz')
    start = int(ck['done'])
    P[:start], rx_xy[:start], covered[:start] = ck['P'][:start], ck['rx_xy'][:start], ck['covered'][:start]
    print(f'resuming after {start} layouts', flush=True)
start = max(start, L0)
for l in range(L1):
    cars_xy, cars_yaw = np.zeros((NCARS, 2)), np.zeros(NCARS)
    for i, c_ in enumerate(cars):                         # the cars of the power maps, the same draws
        q = free_xy[rng.integers(len(free_xy))] + rng.uniform(-cell / 2, cell / 2, 2)
        yaw = float(rng.uniform(0, 2 * np.pi))
        cars_xy[i], cars_yaw[i] = q, yaw
        if l >= start:
            c_.position = mi.Point3f(float(q[0]), float(q[1]), 0.0)
            c_.orientation = mi.Point3f(yaw, 0.0, 0.0)
    if l < start:
        continue
    t0 = time.time()
    Pl = beam_powers(channels())
    P[l][:, free] = Pl
    rx_xy[l][free] = xy0
    covered[l][free] = inside_cars(xy0, cars_xy, cars_yaw, margin=0.1)   # a user cannot stand there in this layout
    print(f'layout {l + 1}/{L}: {time.time() - t0:.0f} s; receivers with paths {np.mean(Pl.max(0) > 0):.3f}; '
          f'receivers inside a car {covered[l][free].mean():.3f}', flush=True)
    if (l + 1) % 10 == 0 and l + 1 < L1:
        np.savez(out + '.part.npz', P=P, rx_xy=rx_xy, covered=covered, done=l + 1)
P_empty = np.zeros((M, cells.shape[0]), np.float32)
P_empty[:, free] = P_empty_free
np.savez_compressed(out, P=P, P_empty=P_empty, cells=cells, free=free, bs=bs, cell=cell, rx_xy=rx_xy, covered=covered,
                    layouts=[L0, L1])
if os.path.exists(out + '.part.npz'):
    os.remove(out + '.part.npz')
print('saved', out, flush=True)
