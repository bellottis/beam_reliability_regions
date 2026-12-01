#!/bin/bash
#SBATCH --job-name=beams-full-cpu
#SBATCH --partition=short
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=%x_%j.out

# Same as job_full.sbatch on a CPU node (LLVM), when the GPU queue is long or the GPU failed.
source env_explorer.sh
python make_sionna_dataset.py --cpu --out "$OUT" "$@"
