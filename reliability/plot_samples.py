"""All samples of a site in space, in four views: by scenario, by role in the
split, by outcome Y, and as trajectories.

    python reliability/plot_samples.py <run_folder> [norm|m]

<run_folder> is an output folder of one_per_traj.py (it contains site_data.npz).
Coordinates: 'norm' (default) = the model input on [0,1]^2; 'm' = metres with
equal scales. The figure (all_samples.pdf/png) is written to <run_folder>.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

out = sys.argv[1]
coords = sys.argv[2] if len(sys.argv) > 2 else 'norm'
d = np.load(os.path.join(out, 'site_data.npz'))
pos = d['pos_norm'] if coords == 'norm' else d['pos_m']
seq, scen, Y = d['seq'], d['scen'], d['Y']
XL, YL = (('normalised position 1 (north-south)', 'normalised position 2 (east-west)')
          if coords == 'norm' else ('north-south (m)', 'east-west (m)'))
role = np.full(len(seq), 'pool', dtype=object)
role[d['tr']], role[d['va']] = 'beam-train', 'beam-val'

C = {'blue': '#2a78d6', 'orange': '#eb6834', 'aqua': '#1baf7a', 'yellow': '#eda100',
     'grey': '#b8b7b0', 'ink': '#0b0b0b'}
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': '#e6e5e0', 'grid.linewidth': 0.8})
span = np.ptp(pos, 0)
if coords == 'norm':                  # square panels in a 2 x 2 grid
    fig, axs = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(13, 12.5))
    axs = axs.flatten()
else:                                 # long strips stacked
    fig, axs = plt.subplots(4, 1, sharex=True, sharey=True,
                            figsize=(11, 1.0 + 4 * (0.6 + 9.4 * span[1] / span[0])))


def dot(ax, m, color, label, size=2, z=1):
    ax.scatter(*pos[m].T, s=size, color=color, lw=0, zorder=z, rasterized=True,
               label=f'{label} ({m.sum()} samples, {len(np.unique(seq[m]))} trajectories)')


# 1- by scenario
for s_, c_ in [(8, C['orange']), (9, C['blue'])]:
    dot(axs[0], scen == s_, c_, f'scenario {s_}')
axs[0].set_title('All samples, by scenario', fontsize=10, loc='left')

# 2- by role in the split
for r_, c_ in [('pool', C['blue']), ('beam-train', C['orange']), ('beam-val', C['aqua'])]:
    dot(axs[1], role == r_, c_, r_, z=2 if r_ != 'pool' else 1)
axs[1].set_title('By role: beam predictor (train / val) and reliability pool',
                 fontsize=10, loc='left')

# 3- by outcome (failures on top, slightly larger)
dot(axs[2], Y == 1, C['grey'], r'success, $Y = 1$')
dot(axs[2], Y == 0, C['ink'], r'failure, $Y = 0$ (best beam not in top-$k_0$)', size=4, z=3)
axs[2].set_title(f'By outcome (k0 = {int(d["k0"])}); failures drawn on top',
                 fontsize=10, loc='left')

# 4- as trajectories: consecutive samples of a pass joined by a line
for t in np.unique(seq):
    m = np.flatnonzero(seq == t)
    axs[3].plot(*pos[m].T, lw=0.5, alpha=0.6,
                color=C['orange'] if scen[m[0]] == 8 else C['blue'])
    axs[3].plot(*pos[m[0]], 'o', ms=1.5, color=C['ink'])      # start of the pass
axs[3].set_title('As trajectories (one line per pass; dot: first sample;\norange: '
                 'scenario 8, blue: scenario 9)', fontsize=10, loc='left')

for ax in axs[:3]:
    leg = ax.legend(frameon=False, fontsize=8, loc='upper right', markerscale=4)
for ax in axs:
    ax.set_aspect('equal', adjustable='box')
    ax.set_ylabel(YL)
    if coords == 'norm':
        ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
for ax in (axs[2:] if coords == 'norm' else axs[-1:]):
    ax.set_xlabel(XL)
fig.tight_layout()
fig.savefig(os.path.join(out, 'all_samples.pdf'), bbox_inches='tight')
fig.savefig(os.path.join(out, 'all_samples.png'), dpi=150, bbox_inches='tight')
print(f'Saved in {out}')
