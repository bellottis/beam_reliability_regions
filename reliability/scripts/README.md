# Scripts of the power-map subsection (`report/powermap_subsection.tex`)

The data are the run folders written by `synthetic/powermap_nn.py`, in `~/Downloads/powermap_canyon_v2`. To use another
location, set the environment variable `POWERMAP_DATA`. For each setting, seed 0 is the folder itself and seeds 1–4 are in
`seeds/<folder>_nn<seed>`. Run everything from this folder; the notebook runs need the project environment (`nbformat`,
`torch`).

| script | what it produces | used in the report |
|---|---|---|
| `common.py` | shared helpers: folders, Hoeffding–Bentkus p-values, FST, float64 loading, notebook runner | — |
| `recompute_k64.py <folder>` or `--all` | `pool_k64.npz`, `eval_k64.npz`, `truth_k64.npz`: all 64 beams in float64, from the saved network | input of the adaptive notebooks and of `adaptive.py` |
| `eval_numbers.py` | numbers before calibration, on the 20,000 evaluation points | `tab:powermap`, `tab:powermap_p`, `tab:train_density`, the "Truth for the network", "Effect of the training density" and "Accuracy and confidence" paragraphs |
| `run_ltt_seeds.py gauss` | the two LTT notebooks for σ = 25 m, with and without noise, 5 trainings → `seeds/ltt_gauss/` | 5-training ranges in "Results of the calibration" |
| `run_ltt_seeds.py s40` | σ = 40 vs 25 m with noise, 5 trainings, plus the local risk → `seeds/ltt_s40_vs_s25/` | `tab:local_risk` |
| `run_ltt_seeds.py s40_both` | σ = 40 and 25 m, with and without noise, first training → `ltt_s40_both/` | `tab:powermap_ltt_s40`, `tab:powermap_adaptive_s40` |
| `run_ltt_seeds.py sweep` | σ = 15, 25, 40, 60 m and uniform, 5 trainings → `seeds/sigma_sweep/sigma_sweep_all_eval.csv` | `fig:sigma_sweep`, the σ-sweep text |
| `figures.py conf_vs_dist` | `report/figures/powermap_conf_vs_dist.png` | `fig:conf_vs_dist` |
| `figures.py sigma_sweep` | `report/figures/powermap_sigma_sweep.png` (after `run_ltt_seeds.py sweep`) | `fig:sigma_sweep` |
| `figures.py p3_hist` | `DATA/figures_overview_gauss/5_p3_hist.png` | histogram of $p^3$ (draft) |
| `figures.py train_density` | `report/figures/powermap_train_density.png` | `fig:train_density` |
| `figures.py ltt_regions` | `report/figures/powermap_ltt_regions_s25.png` (after `run_ltt_seeds.py gauss`) | `fig:powermap_ltt_regions` |
| `python -c "import figures; figures.ltt_regions(40)"` | `report/figures/powermap_ltt_regions_s40.png` (after `run_ltt_seeds.py s40_both`) | `fig:powermap_ltt_regions_s40` |
| `adaptive.py map` | `report/figures/powermap_adaptive_regions.png` | `fig:powermap_adaptive` |
| `adaptive.py rings` | sets against rings at the λ certified by the sets | `tab:adaptive_rings` |
| `adaptive.py constraints` | rule / sets / sets and rule / rings → `ltt_adaptive_k64/constraints.csv` | `tab:adaptive_multi` |
| `adaptive.py kmax` | K = {1..32} against K = {1..64} | discussion (why K stops at 32) |
| `check_fresh_cal.py` | outage with fresh calibration sets against subsets of one reservoir → `ltt_fresh_check/fresh_vs_reservoir.csv` | footnote of the "Calibration" paragraph |

The main tables `tab:powermap_ltt` and `tab:powermap_adaptive` and the adaptive results come from the notebooks
`ltt_sionna_powermap_gauss.ipynb` and `ltt_sionna_adaptive_k_gauss.ipynb` themselves. The figures of the overview come from
`powermap_overview.ipynb`.
## Order to reproduce everything

1. Train the networks with `synthetic/powermap_nn.py`.
2. `python recompute_k64.py --all`
3. Re-run the two `_gauss` LTT notebooks.
4. `python run_ltt_seeds.py gauss`, then `s40`, `s40_both` and `sweep`.
5. `python figures.py all`, `python adaptive.py map`
6. `python eval_numbers.py`, `python adaptive.py rings` and `python adaptive.py constraints` for the numbers in the text.

## Notes

* The adaptive rule needs scores and losses in float64 and a λ grid down to $10^{-12}$ (`LAMS_ADAPTIVE` in `common.py`).
  In float32, $1 - \pi^{32}$ is rounded to 0 for 15–19% of the samples.
* The calibration sets are drawn fresh in the notebooks (`draw_cal`): x from the evaluation points, Y ~ Bernoulli(p^k(x)); for the
  adaptive rule one uniform U gives Y^k = 1{U < p^k(x)} for all k. `pool.npz` is no longer used by the LTT notebooks: subsets of one
  fixed sample share its sampling error and bias the outage (`check_fresh_cal.py`).
* All numbers are on the evaluation points, i.e. at the users' positions. The maps are drawn at the cell centres.
