#!/bin/bash
#SBATCH --job-name=beams-full
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=%x_%j.out

# Full dataset on the GPU. Extra arguments are passed on, e.g.
#   sbatch job_full.sbatch --phases pool
#   sbatch job_full.sbatch --phases eval_px,eval_grid --set seed=1
source env_explorer.sh
python make_sionna_dataset.py --out "$OUT" "$@"
