#!/bin/bash
#SBATCH --job-name=sionna-bank-cpu
#SBATCH --partition=short
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=%x_%A_%a.out

# Bank mode of make_sionna_dataset.py on the etoile scene, on CPU nodes (LLVM ray tracing).
# A job array: task k traces the layouts l = k mod (number of tasks), in parallel; the last task
# to finish writes pool.npz, eval_px.npz and eval_grid.npz (or run the merge by hand, below).
#   sbatch job_bank_cpu.sbatch smoke                 # one small job first: check it runs, read the s/layout
#   sbatch --array=0-9 job_bank_cpu.sbatch           # full run, 10 tasks (keep the same count on resubmission)
#   sbatch job_bank_cpu.sbatch merge                 # only if the automatic merge did not happen
# A task that hits the time limit resumes from bank_shard<k>of<K>_partial.npz when the same array is
# submitted again (finished tasks exit at once).
# Extra overrides: EXTRA='n_layouts=100 samples_per_src=200000' sbatch --array=0-9 job_bank_cpu.sbatch
export OUT=${OUT:-/scratch/$USER/sionna_beams/etoile_bank}
source env_explorer.sh
S=('scene="etoile"' 'bs=[-36.59,-65.02,25]' 'region=[-257,3,-93,167]'
   'clusters=[[0.22,0.59,8,0.30],[0.50,0.82,8,0.25],[0.76,0.36,6,0.20]]'
   'background=0.25' 'n_cars=25' 'grid_step=1.5' 'car_ring=[-127,37,60,110]')
if [ "$1" = smoke ]; then
    python make_sionna_dataset.py --cpu --out "$OUT/../bank_smoke_$SLURM_JOB_ID" --phases bank \
        --set "${S[@]}" n_layouts=2 n_pool=200 n_eval=50 R_eval=20 R_grid=4 grid_step=8.0 $EXTRA
    exit
fi
K=${SLURM_ARRAY_TASK_COUNT:-1}
k=${SLURM_ARRAY_TASK_ID:-0}
PH=bank
[ "$1" = merge ] && PH=bank_merge && K=${NSHARDS:?set NSHARDS to the array size used}
python make_sionna_dataset.py --cpu --out "$OUT" --phases $PH \
    --set "${S[@]}" seed=0 n_shards=$K shard=$k $EXTRA
