#!/bin/bash
#SBATCH --job-name=etoile-gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=%x_%j.out

# One phase of the etoile dataset on a GPU. Choose the GPU type on the command line
# (it overrides --gres above); the A100 driver breaks OptiX, test a type first:
#   sbatch --gres=gpu:h200:1 job_etoile_gpu.sbatch test        # ~5 min: --inspect only
#   sbatch --gres=gpu:h200:1 job_etoile_gpu.sbatch pool        # then the phases, in parallel
#   sbatch --gres=gpu:h200:1 job_etoile_gpu.sbatch eval_px
#   sbatch --gres=gpu:h200:1 job_etoile_gpu.sbatch eval_grid
# 8 h limit: a phase that is not done resumes from <phase>_partial.npz when submitted again.
export OUT=${OUT:-/scratch/$USER/sionna_beams/etoile}
source env_explorer.sh
nvidia-smi --query-gpu=name,driver_version --format=csv
if [ "$1" = test ]; then
    python make_sionna_dataset.py --inspect --out "$OUT/../gputest_$SLURM_JOB_ID" \
        --set 'scene="etoile"' 'bs=[-36.59,-65.02,25]' 'region=[-257,3,-93,167]'
    exit
fi
bash run_etoile.sh "${1:?give a phase: test, pool, eval_px or eval_grid}"
