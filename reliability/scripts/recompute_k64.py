"""Re-apply the saved network of a run to its pool / evaluation / cell positions and save all 64 columns of rank, pi^k and p^k
in float64 (powermap_nn.py saved only the top 32, in float32): pool_k64.npz, eval_k64.npz, truth_k64.npz next to the
originals. Checks that the first 32 columns reproduce the saved files (ties between beams with equal softmax may swap).

    python recompute_k64.py <folder> [<folder> ...]       (folders relative to DATA, e.g. snr15_train_bs_s25)
    python recompute_k64.py --all                         (every folder used by the report)
"""
import os
import sys

import numpy as np
import torch

from common import DATA, REL, M, SEEDS, folder

sys.path.insert(0, REL)
from original_repo import ORIGINAL_REPO           # noqa: E402
sys.path.insert(1, ORIGINAL_REPO)
import train_test_func as func                      # noqa: E402  (jmoraispk/Position-Beam-Prediction)
from beam_predictors import NN_PARAMS               # noqa: E402

ALL = ([folder(s, sd, True) for s in (15, 25, 40, 60, None) for sd in SEEDS] + [folder(25, sd, False) for sd in SEEDS]
       + [folder(40, 0, False), folder(None, 0, False)])


def recompute(f):
    d = os.path.join(DATA, f)
    t, pool, ev = (dict(np.load(os.path.join(d, n + '.npz'))) for n in ('truth', 'pool', 'eval'))
    cells, cell, q = t['cells'], float(t['cell']), t['q'].astype(float)
    lo, span = cells.min(0) - cell / 2, np.ptp(cells, 0) + cell               # the normalisation of powermap_nn.py
    model = func.NN_FCN(2, M, NN_PARAMS['nodes_per_layer'], NN_PARAMS['layers'])
    model.load_state_dict(torch.load(os.path.join(d, 'NN', 'model_checkpoint', 'nn_position_beam_pred'), map_location='cpu'))
    model.eval()

    def at(x, ci):
        with torch.no_grad():
            z = model(torch.tensor((np.asarray(x) - lo) / span, dtype=torch.float32)).numpy().astype(float)
        sp = np.exp(z - z.max(1, keepdims=True)); sp /= sp.sum(1, keepdims=True)
        r = np.argsort(-sp, 1, kind='stable')
        return dict(rank=r.astype(np.int16), pik=np.cumsum(np.take_along_axis(sp, r, 1), 1),
                    pk=np.cumsum(np.take_along_axis(q[ci], r, 1), 1))

    P, E, C = at(pool['x'], pool['cell_idx']), at(ev['x'], ev['cell_idx']), at(cells, np.arange(len(cells)))
    for name, new, old in (('pool', P, pool), ('eval', E, ev), ('truth', C, t)):
        same = np.mean(new['rank'][:, :32] == old['rank'][:, :32])
        print(f'{f} {name}: top-32 ranking identical for {same:.5f} of the entries, max |pi^k - saved| '
              f'{np.abs(new["pik"][:, :32] - old["pik"]).max():.1e}')
    np.savez_compressed(os.path.join(d, 'pool_k64.npz'), x=pool['x'], best=pool['best'], cell_idx=pool['cell_idx'], **P)
    np.savez_compressed(os.path.join(d, 'eval_k64.npz'), x=ev['x'], cell_idx=ev['cell_idx'], **E)
    np.savez_compressed(os.path.join(d, 'truth_k64.npz'), cells=cells, bs=t['bs'], **C)


if __name__ == '__main__':
    for f in (ALL if sys.argv[1:] == ['--all'] else sys.argv[1:]):
        recompute(f)
