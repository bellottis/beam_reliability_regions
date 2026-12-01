"""Power maps per beam with random cars in a Sionna RT scene (RadioMapSolver, one call per beam and layout).
    python sionna_powermaps.py scene bx by bz n_layouts n_cars cell     e.g. simple_street_canyon 0 0.2 10 100 100 2
Saves rm_<scene>.npz: P (L, M, ny, nx) path gain per layout and beam, P_empty (no cars), cell centres, free mask.
"""
import sys
import time

import drjit as dr
import mitsuba as mi
import numpy as np
import sionna.rt as rt
from sionna.rt import (ITURadioMaterial, PlanarArray, RadioMapSolver, SceneObject, Transmitter, load_scene)

name = sys.argv[1]
BS = [float(v) for v in sys.argv[2:5]]
L, NCARS, CELL = int(sys.argv[5]), int(sys.argv[6]), float(sys.argv[7])
FREQ, N, M = 3.5e9, 16, 64
rng = np.random.default_rng(0)
arr = dict(vertical_spacing=0.5, horizontal_spacing=0.5, pattern='iso', polarization='V')
F = np.exp(2j * np.pi * np.outer(np.arange(N), np.arange(M)) / M) / np.sqrt(N)     # 3GPP / Sionna grid of beams

sc = load_scene(getattr(rt.scene, name))
sc.frequency = FREQ
sc.tx_array = PlanarArray(num_rows=1, num_cols=N, **arr)
sc.rx_array = PlanarArray(num_rows=1, num_cols=1, **arr)
bb = sc.mi_scene.bbox()
lo, hi = np.array(bb.min).ravel(), np.array(bb.max).ravel()
ctr = (lo + hi) / 2
# orientation (yaw, pitch, roll) = 0: boresight along +x (the main street), ULA axis along y (across it); with
# isotropic elements only the axis matters: beam m serves the cone of directions with cos(angle to y) = u_m
sc.add(Transmitter(name='bs', position=mi.Point3f(*BS), orientation=mi.Point3f(0.0, 0.0, 0.0)))
mat = ITURadioMaterial('car-metal', 'metal', thickness=0.01)
cars = [SceneObject(fname=rt.scene.low_poly_car, name=f'car{i}', radio_material=mat) for i in range(NCARS)]
if cars:
    sc.edit(add=cars)
solver = RadioMapSolver()
kw = dict(center=mi.Point3f(float(ctr[0]), float(ctr[1]), 1.5), orientation=mi.Point3f(0, 0, 0),
          size=mi.Point2f(float(hi[0] - lo[0]), float(hi[1] - lo[1])), cell_size=mi.Point2f(CELL, CELL),
          samples_per_tx=10 ** 7, max_depth=5, los=True, specular_reflection=True, diffuse_reflection=False,
          refraction=False, diffraction=True, edge_diffraction=True)


SEED = 42                                                  # ray sampling of the solver: fixed, so that only
                                                           # the cars and the beam change between maps


def maps():
    out = []
    for m in range(M):
        f = F[:, m]
        pv = (dr.cuda.ad.TensorXf(np.real(f).astype(np.float32)), dr.cuda.ad.TensorXf(np.imag(f).astype(np.float32)))
        rm = solver(sc, precoding_vec=pv, seed=SEED, **kw)      # same rays for every beam and layout
        out.append(np.array(rm.path_gain)[0])
    return np.stack(out), rm


# free cells: covered in the map without cars (one beam sweep, used also to place the cars)
t0 = time.time()
for c in cars:
    c.position = mi.Point3f(0.0, 0.0, -100.0)
P_empty, rm = maps()
cc = np.array(rm.cell_centers).reshape(-1, 3)
free = P_empty.max(0).ravel() > 0
print(f'{name}: map {P_empty.shape[1:]} cells of {CELL} m, free {free.mean():.2f}; 64 beams in {time.time() - t0:.0f} s', flush=True)
free_xy = cc[free, :2]
Ps = []
for l in range(L):
    t0 = time.time()
    for c in cars:
        q = free_xy[rng.integers(len(free_xy))] + rng.uniform(-CELL / 2, CELL / 2, 2)
        c.position = mi.Point3f(float(q[0]), float(q[1]), 0.0)
        c.orientation = mi.Point3f(float(rng.uniform(0, 2 * np.pi)), 0.0, 0.0)
    P, _ = maps()
    Ps.append(P.astype(np.float32))
    print(f'  layout {l + 1}/{L}: {time.time() - t0:.0f} s', flush=True)
np.savez_compressed(f'rm_{name}.npz', P=np.stack(Ps), P_empty=P_empty, cells=cc, free=free, bs=BS, cell=CELL)
print('saved', flush=True)
