"""High-quality pictures of any Sionna scene around a BS: one random layout of cars, the BS, four cameras, and the received
power (one isotropic antenna at the BS, all paths) on a square around it.
    python sionna_render_scene.py <scene or scene.xml> bx by bz [half_side_m] [n_cars] [tag]
The street-level and the close-up cameras are put at outdoor cells in line of sight of the BS (the strongest cells at
40-80 m and 90-130 m), so that they are never inside a building. Writes <tag>_{overview,closer,street,top}[_power].png.
"""
import os
import sys

import mitsuba as mi
import numpy as np
import sionna.rt as rt
from sionna.rt import Camera, ITURadioMaterial, PlanarArray, RadioMapSolver, SceneObject, Transmitter, load_scene

name = sys.argv[1]
BS = [float(v) for v in sys.argv[2:5]]
HALF = float(sys.argv[5]) if len(sys.argv) > 5 else 150.0
NCARS = int(sys.argv[6]) if len(sys.argv) > 6 else 100
TAG = sys.argv[7] if len(sys.argv) > 7 else os.path.basename(os.path.dirname(name)) if os.path.exists(name) else name
RES, SPP = (1920, 1080), 512
rng = np.random.default_rng(1)
el = dict(vertical_spacing=0.5, horizontal_spacing=0.5, pattern='iso', polarization='V')

sc = load_scene(name if os.path.exists(name) else getattr(rt.scene, name))
sc.frequency = 3.5e9
sc.tx_array = PlanarArray(num_rows=1, num_cols=1, **el)
sc.rx_array = PlanarArray(num_rows=1, num_cols=1, **el)
sc.add(Transmitter(name='bs', position=mi.Point3f(*BS), orientation=mi.Point3f(0.0, 0.0, 0.0),
                   display_radius=2.0))                     # marker of 2 m (by default it scales with the scene)
kw = dict(center=mi.Point3f(BS[0], BS[1], 1.5), orientation=mi.Point3f(0, 0, 0), size=mi.Point2f(2 * HALF, 2 * HALF),
          cell_size=mi.Point2f(1.0, 1.0), samples_per_tx=10 ** 8, max_depth=5, refraction=False, diffraction=True,
          edge_diffraction=True, seed=42)

rm0 = RadioMapSolver()(sc, **kw)
cc = np.array(rm0.cell_centers).reshape(-1, 3)
g0 = np.array(rm0.path_gain)[0].ravel()
bb = sc.mi_scene.bbox()
lo_s, hi_s = np.array(bb.min).ravel(), np.array(bb.max).ravel()
inside = (cc[:, 0] > lo_s[0] + 1) & (cc[:, 0] < hi_s[0] - 1) & (cc[:, 1] > lo_s[1] + 1) & (cc[:, 1] < hi_s[1] - 1)
free = (g0 > 0) & inside                     # outdoor cells on the ground of the scene (rays also reach the void around it)
fxy = cc[free, :2]
mat = ITURadioMaterial('car-metal', 'metal', thickness=0.01, color=(0.8, 0.1, 0.1))   # red: for the pictures only
cars = [SceneObject(fname=rt.scene.low_poly_car, name=f'car{i}', radio_material=mat) for i in range(NCARS)]
sc.edit(add=cars)
for c in cars:
    q = fxy[rng.integers(len(fxy))] + rng.uniform(-0.5, 0.5, 2)
    c.position = mi.Point3f(float(q[0]), float(q[1]), 0.0)
    c.orientation = mi.Point3f(float(rng.uniform(0, 2 * np.pi)), 0.0, 0.0)
rm = RadioMapSolver()(sc, **kw)
g = np.array(rm.path_gain)[0]
gdb = 10 * np.log10(g[g > 0])
vmin, vmax = float(np.percentile(gdb, 2)), float(np.percentile(gdb, 99.5))


def los_cell(d_lo, d_hi):
    # the strongest outdoor cell (empty scene) at a distance d_lo..d_hi from the BS: in line of sight of it
    d = np.linalg.norm(fxy - np.array(BS[:2]), axis=1)
    m = (d > d_lo) & (d < d_hi)
    if not m.any():
        m = d > 0
    i = np.flatnonzero(m)[np.argmax(g0[free][m])]
    return fxy[i]


s_xy, c_xy = los_cell(40, 80), los_cell(90, 130)
P = lambda *v: mi.Point3f(*map(float, v))
cams = {
    'overview': Camera(position=P(BS[0] - 1.2 * HALF, BS[1] - 1.2 * HALF, HALF), look_at=P(BS[0], BS[1], 0)),
    'closer': Camera(position=P(c_xy[0], c_xy[1], 35), look_at=P(BS[0], BS[1], 3)),
    'street': Camera(position=P(s_xy[0], s_xy[1], 4), look_at=P(BS[0], BS[1], BS[2] * 0.6)),
    'top': Camera(position=P(BS[0], BS[1], 2.6 * HALF), look_at=P(BS[0], BS[1], 0)),
}
print(f'{TAG}: {free.mean():.2f} of the {2 * HALF:.0f} m square outdoor; path gain {vmin:.0f} .. {vmax:.0f} dB; '
      f'street camera at {np.round(s_xy, 1)}, close-up camera at {np.round(c_xy, 1)}', flush=True)
# sky and lighting: an HDR environment map if one is given (env. variable ENVMAP), otherwise a black background; the
# marker of the BS (a sphere of fixed size) only in the distant views, where it does not hide the scene
env = dict(envmap=os.environ['ENVMAP']) if os.environ.get('ENVMAP') else {}
far = {'overview', 'closer', 'street', 'top'}        # the BS marker in every view (display_radius = 2 m)
for view, cam in cams.items():
    sc.render_to_file(camera=cam, filename=f'{TAG}_{view}.png', resolution=RES, num_samples=SPP, fov=45,
                      show_devices=view in far, **env)
for view in ['overview', 'closer', 'top']:
    sc.render_to_file(camera=cams[view], filename=f'{TAG}_{view}_power.png', resolution=RES, num_samples=SPP, fov=45,
                      show_devices=view in far, radio_map=rm, rm_metric='path_gain', rm_db_scale=True, rm_vmin=vmin,
                      rm_vmax=vmax, **env)
print(f'{TAG}: rendered', flush=True)
