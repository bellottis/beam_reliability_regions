# Synthetic dataset (Sionna RT) with a known reliability region

Goal: a dataset where P(Y = 1 | x) is known, so the estimated set
X̂_R = {x : π(x) ≥ 1 − λ} (π = top-k0 softmax mass of the beam NN, λ from LTT)
can be compared with the true X_R = {x : p(x) ≥ p_R}.

`make_sionna_dataset.py` (run on Explorer, GPU) ray-traces a street scene with one BS
(N-element ULA, M-beam oversampled DFT codebook) and i.i.d. UE positions drawn from a
non-uniform density (clusters + background). The randomness is generated inside Sionna:
random car layout per solve, GPS error, cm-scale jitter (fading), thermal noise on the
measured beam powers. See the docstring for the outputs.

Steps on Explorer:

```bash
sbatch job_first.sbatch                       # checks, --inspect and --smoke (GPU, else CPU)
sbatch job_full.sbatch                        # full run on an A100 (8 h limit)
sbatch job_full_cpu.sbatch                    # or: the same on a CPU node (2-day limit)
```

Faster: **bank mode** (`--phases bank`, one job writes all three files). Each of `n_layouts`
random car layouts is ray-traced once with receivers on a fixed grid of the free area
(`rx_step`); every draw then picks a layout, the grid receiver nearest to x + GPS error, an
independent random phase per path (fading) and thermal noise, without new solves. Points stay
i.i.d. given the bank.

On CPU nodes (the GPUs do not work on Explorer), as a job array: task k traces the layouts
l = k mod (number of tasks), and the last task to finish merges them into the three files (same
result for any number of tasks).

```bash
sbatch job_bank_cpu.sbatch smoke                 # one small job: check it runs, read the s/layout
sbatch --array=0-9 job_bank_cpu.sbatch           # full etoile run, 10 parallel tasks
sbatch --array=0-9 job_bank_cpu.sbatch           # again after a time limit: resumes (same task count)
NSHARDS=10 sbatch job_bank_cpu.sbatch merge      # only if the automatic merge did not happen
```

Copy `pool.npz`, `eval_px.npz`, `eval_grid.npz` and the `config_*.json` files back (a stopped phase resumes from `<phase>_partial.npz` when rerun with the same `--out`), then locally:

```bash
python reliability/synthetic/run_reliability.py <data_folder>
```

NN beam predictor, π(x) = top-k0 softmax mass, λ by plug-in, ERM, LTT-Bonferroni on the
surrogate loss and LTT-FST on the false inclusion (HB p-values; FST-bin = exact binomial),
over `n_reps` calibration sets; every set is scored against the true X_R
(`summary.txt`, `risk_curves.png`, `pi_vs_p.png`, `maps.png`, in
`~/OneDrive - Northeastern University/Desktop/pbp_results/synth_reliability_<time>/`).

To test without Sionna: `python reliability/synthetic/make_mock_dataset.py <folder>` writes
files of the same format from a toy numpy channel (not for results).
