"""Pictures of the Sionna scene used by sionna_powermaps.py: buildings, BS, one random layout of cars, and the power map of
one beam on top.
    python sionna_render.py simple_street_canyon 0 0.2 10 100 2 [beam]
Writes render_<scene>_top.png, render_<scene>_persp.png, render_<scene>_beam<m>.png.
"""
import sys

import drjit as dr
import mitsuba as mi
import numpy as np
import sionna.rt as rt
from sionna.rt import Camera, ITURadioMaterial, PlanarArray, RadioMapSolver, SceneObject, Transmitter, load_scene

name = sys.argv[1]
BS = [float(v) for v in sys.argv[2:5]]
NCARS, CELL = int(sys.argv[5]), float(sys.argv[6])
BEAM = int(sys.argv[7]) if len(sys.argv) > 7 else 0
N, M = 16, 64
F = np.exp(2j * np.pi * np.outer(np.arange(N), np.arange(M)) / M) / np.sqrt(N)
rng = np.random.default_rng(1)
arr = dict(vertical_spacing=0.5, horizontal_spacing=0.5, pattern='iso', polarization='V')

sc = load_scene(getattr(rt.scene, name))
sc.frequency = 3.5e9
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
sc.edit(add=cars)
kw = dict(center=mi.Point3f(float(ctr[0]), float(ctr[1]), 1.5), orientation=mi.Point3f(0, 0, 0),
          size=mi.Point2f(float(hi[0] - lo[0]), float(hi[1] - lo[1])), cell_size=mi.Point2f(CELL, CELL),
          samples_per_tx=10 ** 7, max_depth=5, refraction=False, diffraction=True, edge_diffraction=True)


def precoder(m):
    f = F[:, m]
    return (dr.cuda.ad.TensorXf(np.real(f).astype(np.float32)), dr.cuda.ad.TensorXf(np.imag(f).astype(np.float32)))


# outdoor cells from the empty scene, then one random layout of cars, as in sionna_powermaps.py
for c in cars:
    c.position = mi.Point3f(0.0, 0.0, -100.0)
rm0 = RadioMapSolver()(sc, precoding_vec=precoder(BEAM), seed=42, **kw)
cc = np.array(rm0.cell_centers).reshape(-1, 3)
free_xy = cc[np.array(rm0.path_gain)[0].ravel() > 0, :2]
for c in cars:
    q = free_xy[rng.integers(len(free_xy))] + rng.uniform(-CELL / 2, CELL / 2, 2)
    c.position = mi.Point3f(float(q[0]), float(q[1]), 0.0)
    c.orientation = mi.Point3f(float(rng.uniform(0, 2 * np.pi)), 0.0, 0.0)
rm = RadioMapSolver()(sc, precoding_vec=precoder(BEAM), seed=42, **kw)

span = float(max(hi[0] - lo[0], hi[1] - lo[1]))
top = Camera(position=mi.Point3f(float(ctr[0]), float(ctr[1]), 2.2 * span), look_at=mi.Point3f(float(ctr[0]), float(ctr[1]), 0))
persp = Camera(position=mi.Point3f(float(ctr[0]) - 0.8 * span, float(ctr[1]) - 0.8 * span, 0.6 * span),
               look_at=mi.Point3f(float(ctr[0]), float(ctr[1]), 0))
sc.render_to_file(camera=top, filename=f'render_{name}_top.png', resolution=(1400, 950), num_samples=128)
sc.render_to_file(camera=persp, filename=f'render_{name}_persp.png', resolution=(1400, 950), num_samples=128)
sc.render_to_file(camera=persp, filename=f'render_{name}_beam{BEAM}.png', resolution=(1400, 950), num_samples=128,
                  radio_map=rm, rm_metric='path_gain', rm_db_scale=True)
print('rendered', flush=True)
