#!/bin/bash
#SBATCH --job-name=etoile-cpu
#SBATCH --partition=short
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=%x_%j.out

# One phase of the etoile dataset on a CPU node (the A100 drivers break OptiX). Submit each
# phase as its own job, they run in parallel:
#   sbatch job_etoile_cpu.sbatch pool
#   sbatch job_etoile_cpu.sbatch eval_px
#   sbatch job_etoile_cpu.sbatch eval_grid
# A job that hits the time limit resumes from <phase>_partial.npz when submitted again.
export OUT=${OUT:-/scratch/$USER/sionna_beams/etoile}
source env_explorer.sh
CPU=1 bash run_etoile.sh "${1:?give a phase: pool, eval_px or eval_grid}"
