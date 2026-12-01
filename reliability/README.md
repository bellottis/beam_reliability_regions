# Reliability set estimation for position-aided beam selection (Task 2)

Applies the modeling-then-calibration method of Dette, Liu & Yu (2026) to the
DeepSense data of this repository. The thresholds (plug-in, calibrated, Eq. 11,
Eq. 18) come from the Task 1 package `relset`, expected in
`~/OneDrive - Northeastern University/PAPERS/repo` (see `relset_repo` in
`reliability_set.py`).

| file | what it does |
|---|---|
| `reliability_set.py` | full pipeline: per-scenario beam predictor, k0, reliability data, trajectory-level calibration over repeated splits, tables and figures |
| `correlation_check.py` | dependence of samples within a trajectory (autocorrelation, ICC, design effect, permutation tests) |
| `condition1_check.py` | how much data has P(Y=1\|x) close to p_R (Condition 1 of the paper) |

## Run

From any directory (the script finds the repository root itself):

```bash
python reliability/reliability_set.py                 # settings at the top of the file
python reliability/correlation_check.py <run_folder>
python reliability/condition1_check.py  <run_folder>
```

`reliability_set.py` writes each run to a new folder
`~/OneDrive - Northeastern University/Desktop/pbp_results/reliability_<time>/`
(not inside the repository, whose path is too long for Windows' 260-character
limit). The folder contains
`summary.txt`, `results.npz`, the figures, the beam-model checkpoints and
`pool_data.npz`, which the two checks read. Run the checks on a run with
`scen_idxs = np.arange(1, 9+1)` to get all scenarios.

## Main settings (top of `reliability_set.py`)

* `scen_idxs`: scenarios; one scenario, or several pooled at calibration.
* `calib_unit`: `'trajectory'` (each pass is one calibration unit) or `'sample'`.
* `top_k = 'k0'`: Y = 1{best beam in top-k0}, with k0 = ceil(b90) from beam-val.
* `reliability_model`: `'softmax'` (top-k0 softmax mass) or `'logreg'`.
* `beam_split`, `rel_split`, `n_rel_reps`, `p_R`, `alphas_table`, `alpha_map`.

All runs are seeded: the same settings give the same beam models and splits.
