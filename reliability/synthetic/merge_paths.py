"""Merge the pieces of a split sionna_paths.py run into one paths file.

    python merge_paths.py out.npz piece1.npz[:l0:l1] piece2.npz[:l0:l1] ...
A piece is a final file of sionna_paths.py (it stores its range in 'layouts') or a checkpoint '.part.npz' (layouts 0..done,
or the range given after the colons). Every layout must come from exactly one piece.
"""
import sys

import numpy as np

out, pieces = sys.argv[1], sys.argv[2:]
P = rx = cov = base = None
have = None
for spec in pieces:
    f, *r = spec.split(':')
    d = np.load(f)
    if r:
        l0, l1 = map(int, r)
    elif 'layouts' in d.files:
        l0, l1 = map(int, d['layouts'])
    else:
        l0, l1 = 0, int(d['done'])
    if P is None:
        P, rx = np.zeros_like(d['P']), np.zeros_like(d['rx_xy'])
        cov = np.zeros(P.shape[:1] + P.shape[2:], bool)
        have = np.zeros(len(P), bool)
    if 'P_empty' in d.files and base is None:
        base = {k: d[k] for k in ('P_empty', 'cells', 'free', 'bs', 'cell')}
    assert not have[l0:l1].any(), f'layouts {l0}..{l1} given twice'
    assert (d['P'][l0:l1].reshape(l1 - l0, -1).max(1) > 0).all(), f'{f}: empty layouts in {l0}..{l1}'
    P[l0:l1], rx[l0:l1], have[l0:l1] = d['P'][l0:l1], d['rx_xy'][l0:l1], True
    if 'covered' in d.files:
        cov[l0:l1] = d['covered'][l0:l1]
    print(f'{f}: layouts {l0 + 1}..{l1}')
assert have.all(), f'missing layouts: {np.flatnonzero(~have) + 1}'
np.savez_compressed(out, P=P, rx_xy=rx, covered=cov, **base)
print('saved', out, P.shape)
