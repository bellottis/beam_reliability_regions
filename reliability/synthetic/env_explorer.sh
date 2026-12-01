# Sourced by the job files: the conda environment of certified-beam-regions/sionna
# (module load anaconda3; conda create -n sionna python=3.11; pip install sionna-rt numpy matplotlib)
module load anaconda3
eval "$(conda shell.bash hook)"
conda activate ${SIONNA_ENV:-sionna}
echo "host $(hostname) | conda env: ${CONDA_DEFAULT_ENV:-none} ($CONDA_PREFIX) | python: $(which python)"
# the env's libstdc++ before the module's older one (libLLVM needs GLIBCXX_3.4.30)
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# LLVM for the CPU fallback (installed once)
ls "$CONDA_PREFIX"/lib/libLLVM*.so* >/dev/null 2>&1 || conda install -y -q -c conda-forge llvmdev
export DRJIT_LIBLLVM_PATH=$(ls "$CONDA_PREFIX"/lib/libLLVM*.so* | head -1)
python -c "import mitsuba; print('mitsuba', mitsuba.__version__)" \
    || { echo "ERROR: mitsuba not importable with this python (see the line above)"; exit 1; }

# run from the folder of the job files; the script must be there too
cd "${SLURM_SUBMIT_DIR:-.}"
if [ ! -f make_sionna_dataset.py ]; then
    echo "ERROR: make_sionna_dataset.py not found in $(pwd). Put it next to the job files and run sbatch from that folder."
    exit 1
fi
OUT=${OUT:-/scratch/$USER/sionna_beams/run0}
mkdir -p "$OUT"
