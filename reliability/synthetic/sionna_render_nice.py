"""High-quality pictures of the street-canyon scene: one random layout of cars, the BS, several cameras, and the received
power (one isotropic antenna at the BS, all paths) on the ground.
    python sionna_render_nice.py [n_cars]
Writes canyon_*.png (1920 x 1080, 512 samples per pixel).
"""
import sys

import mitsuba as mi
import numpy as np
import sionna.rt as rt
from sionna.rt import Camera, ITURadioMaterial, PlanarArray, RadioMapSolver, SceneObject, Transmitter, load_scene

NCARS = int(sys.argv[1]) if len(sys.argv) > 1 else 100
BS = [0.0, 0.2, 10.0]
RES, SPP = (1920, 1080), 512
rng = np.random.default_rng(1)
el = dict(vertical_spacing=0.5, horizontal_spacing=0.5, pattern='iso', polarization='V')

sc = load_scene(rt.scene.simple_street_canyon)
sc.frequency = 3.5e9
sc.tx_array = PlanarArray(num_rows=1, num_cols=1, **el)          # one antenna: the total received power, no beam
sc.rx_array = PlanarArray(num_rows=1, num_cols=1, **el)
sc.add(Transmitter(name='bs', position=mi.Point3f(*BS), orientation=mi.Point3f(0.0, 0.0, 0.0)))
bb = sc.mi_scene.bbox()
lo, hi = np.array(bb.min).ravel(), np.array(bb.max).ravel()
ctr = (lo + hi) / 2
kw = dict(center=mi.Point3f(float(ctr[0]), float(ctr[1]), 1.5), orientation=mi.Point3f(0, 0, 0),
          size=mi.Point2f(float(hi[0] - lo[0]), float(hi[1] - lo[1])), cell_size=mi.Point2f(1.0, 1.0),
          samples_per_tx=10 ** 8, max_depth=5, refraction=False, diffraction=True, edge_diffraction=True, seed=42)

# outdoor cells of the empty scene, then one layout of cars on them
rm0 = RadioMapSolver()(sc, **kw)
cc = np.array(rm0.cell_centers).reshape(-1, 3)
free_xy = cc[np.array(rm0.path_gain)[0].ravel() > 0, :2]
mat = ITURadioMaterial('car-metal', 'metal', thickness=0.01)
cars = [SceneObject(fname=rt.scene.low_poly_car, name=f'car{i}', radio_material=mat) for i in range(NCARS)]
sc.edit(add=cars)
for c in cars:
    q = free_xy[rng.integers(len(free_xy))] + rng.uniform(-0.5, 0.5, 2)
    c.position = mi.Point3f(float(q[0]), float(q[1]), 0.0)
    c.orientation = mi.Point3f(float(rng.uniform(0, 2 * np.pi)), 0.0, 0.0)
rm = RadioMapSolver()(sc, **kw)
g = np.array(rm.path_gain)[0]
gdb = 10 * np.log10(g[g > 0])
vmin, vmax = float(np.percentile(gdb, 2)), float(np.percentile(gdb, 99.5))
print(f'radio map: {g.shape} cells of 1 m, path gain {vmin:.0f} .. {vmax:.0f} dB', flush=True)

P = lambda *v: mi.Point3f(*map(float, v))
cams = {
    'overview': Camera(position=P(-150, -150, 120), look_at=P(0, 0, 0)),
    'closer': Camera(position=P(-95, 2, 28), look_at=P(20, 0, 0)),          # above the main street, looking along it
    'street': Camera(position=P(-85, -3, 6), look_at=P(10, 0, 4)),
    'top': Camera(position=P(float(ctr[0]), float(ctr[1]), 260), look_at=P(float(ctr[0]), float(ctr[1]), 0)),
}
for name, cam in cams.items():
    sc.render_to_file(camera=cam, filename=f'canyon_{name}.png', resolution=RES, num_samples=SPP, fov=45)
    print('rendered', name, flush=True)
for name in ['overview', 'closer', 'top']:
    sc.render_to_file(camera=cams[name], filename=f'canyon_{name}_power.png', resolution=RES, num_samples=SPP, fov=45,
                      radio_map=rm, rm_metric='path_gain', rm_db_scale=True, rm_vmin=vmin, rm_vmax=vmax)
    print('rendered', name, 'with the power map', flush=True)
