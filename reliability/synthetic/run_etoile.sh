#!/bin/bash
# Full etoile dataset. Run from the folder of make_sionna_dataset.py:
#   nohup bash run_etoile.sh > etoile.log 2>&1 &          # all phases, one after the other
#   bash run_etoile.sh eval_px                             # one phase (e.g. parallel Slurm jobs)
#   CPU=1 bash run_etoile.sh ...                           # ray tracing on the CPU (LLVM)
# Rerun the same command after an interruption: every phase resumes from <phase>_partial.npz,
# finished phases (pool.npz, ... present) are skipped.
set -e
OUT=${OUT:-/workspace/sionna_beams/etoile}
S=('scene="etoile"' 'bs=[-36.59,-65.02,25]' 'region=[-257,3,-93,167]'
   'clusters=[[0.22,0.59,8,0.30],[0.50,0.82,8,0.25],[0.76,0.36,6,0.20]]'
   'background=0.25' 'n_cars=25' 'grid_step=1.5' 'car_ring=[-127,37,60,110]')
declare -A SEED=([pool]=0 [eval_px]=1 [eval_grid]=2)
run() {
    if [ -f "$OUT/$1.npz" ]; then echo "$1.npz exists, skipped"; return; fi
    python make_sionna_dataset.py ${CPU:+--cpu} --out "$OUT" --phases "$1" \
        --set "${S[@]}" "seed=${SEED[$1]}"
}
for ph in "${@:-pool eval_px eval_grid}"; do
    for p in $ph; do run "$p"; done
done
echo "done: $OUT"
