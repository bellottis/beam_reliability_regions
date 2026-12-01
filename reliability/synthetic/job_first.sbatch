#!/bin/bash
#SBATCH --job-name=beams-first
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=%x_%j.out

# Checks, geometry (--inspect) and a tiny end-to-end run (--smoke), GPU, else CPU.
# Send back beams-first_<jobid>.out and $OUT/inspect/inspect.png.
source env_explorer.sh
nvidia-smi
python -c "import sionna.rt, mitsuba as mi; print('sionna-rt', sionna.rt.__version__, mi.variant())"

if python make_sionna_dataset.py --inspect --out "$OUT/inspect" \
   && python make_sionna_dataset.py --smoke --out "$OUT/smoke"; then
    echo "=== GPU works ==="
else
    echo "=== GPU failed, trying the CPU ==="
    python make_sionna_dataset.py --cpu --inspect --out "$OUT/inspect" \
    && python make_sionna_dataset.py --cpu --smoke --out "$OUT/smoke" && echo "=== CPU works ==="
fi
ls -la "$OUT/inspect" "$OUT/smoke"
